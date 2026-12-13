from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.approval_agent import ApprovalResult, HumanApprovalAgent
from agents.generation_agent import GenerationAgent
from agents.planning_agent import PlanningAgent
from agents.research_agent import ResearchAgent
from agents.review_agent import ReviewAgent
from agents.scoring_agent import ScoringAgent
from audit.checkpoint_manager import CheckpointManager
from audit.execution_store import ChapterExecutionStore
from audit.safety_validator import SafetyValidator
from models.enums import PipelineStatus, ProviderName
from models.schemas import AuditReport, ChapterPlan, SOPChapter
from pipeline.chapter_catalog import get_chapter_catalog
from rag.citation_validator import CitationValidator


@dataclass
class ChapterExecution:
    """Results produced while processing one SOP chapter."""

    plan: ChapterPlan
    research_result: Any
    chapter: SOPChapter
    review_result: Any
    audit_report: AuditReport
    approval: ApprovalResult


class SOPPipeline:
    """Coordinates the SOP workflow with optional persistent checkpoints."""

    def __init__(self, provider, retriever, top_k: int = 5):
        if provider is None:
            raise ValueError("A language model provider is required.")

        if retriever is None:
            raise ValueError("An evidence retriever is required.")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        self.provider = provider
        self.top_k = top_k

        self.research_agent = ResearchAgent(retriever, top_k=top_k)
        self.planning_agent = PlanningAgent(provider)
        self.generation_agent = GenerationAgent(provider)
        self.review_agent = ReviewAgent(provider)
        self.scoring_agent = ScoringAgent()
        self.approval_agent = HumanApprovalAgent()

        # Deterministic validation components.
        self.safety_validator = SafetyValidator()
        self.citation_validator = CitationValidator()

        self.executions: dict[str, ChapterExecution] = {}
        self.execution_store: ChapterExecutionStore | None = None

    def run_chapter(
        self,
        catalog_plan: ChapterPlan,
        policy_flags: list[str] | None = None,
        required_escalation_elements: list[str] | None = None,
    ) -> ChapterExecution:
        """Run the complete draft-and-audit workflow for one chapter."""

        if not isinstance(catalog_plan, ChapterPlan):
            raise TypeError("catalog_plan must be a ChapterPlan.")

        chapter_id = catalog_plan.chapter_id

        if chapter_id in self.executions:
            raise ValueError(
                f"{chapter_id} has already been processed in this pipeline run."
            )

        # 1. Research.
        research_question = (
            f"{catalog_plan.title}\n"
            f"Objective: {catalog_plan.objective}\n"
            f"Required contents: "
            f"{'; '.join(catalog_plan.key_contents)}"
        )

        research_result = self.research_agent.research(
            chapter_id=chapter_id,
            research_question=research_question,
        )

        if research_result.evidence_count == 0:
            raise ValueError(
                f"No supporting evidence found for {chapter_id}. "
                "Add suitable knowledge-base documents before generation."
            )

        # 2. Planning.
        plan = self.planning_agent.create_plan(
            chapter_id=catalog_plan.chapter_id,
            title=catalog_plan.title,
            objective=catalog_plan.objective,
            research_result=research_result,
            dependencies=catalog_plan.dependencies,
            sequence=catalog_plan.sequence,
        )

        # 3. Generation.
        chapter = self.generation_agent.generate_chapter(
            plan=plan,
            research_result=research_result,
        )

        # 4. Deterministic safety and citation validation.

        # Convert retrieved evidence into the EvidenceChunk objects
        # expected by CitationValidator.
        evidence_chunks = [
            item.evidence for item in research_result.evidence
        ]

        # Check the complete generated chapter text.
        safety_text = "\n".join([
            chapter.title,
            chapter.objective,
            chapter.content,
            *chapter.key_contents,
        ])

        safety_result = self.safety_validator.validate(
            content=safety_text,
            required_escalation_elements=required_escalation_elements,
        )

        citation_result = self.citation_validator.validate(
            citation_ids=chapter.citation_ids,
            evidence_chunks=evidence_chunks,
        )

        # Convert validation failures into scoring hard-fail flags.
        validation_flags = list(policy_flags or [])

        for finding in safety_result.findings:
            validation_flags.append(
                f"SAFETY_{finding.code}: {finding.message}"
            )

        for finding in citation_result.findings:
            validation_flags.append(
                f"CITATION_{finding.code}: {finding.message}"
            )

        # 5. AI review: inspect the draft and its evidence references.
        review_result = self.review_agent.review_chapter(
            plan=plan,
            chapter=chapter,
            research_result=research_result,
        )

        # 6. Scoring: calculate the weighted audit score.
        audit_report = self.scoring_agent.score_chapter(
            plan=plan,
            chapter=chapter,
            research_result=research_result,
            review_result=review_result,
            policy_flags=validation_flags,
            required_escalation_elements=None,
        )

        # 7. Human approval remains pending.
        approval = self.approval_agent.record_decision(
            audit_report=audit_report,
            decision="pending",
            comments="Awaiting review by an authorized human reviewer.",
        )

        execution = ChapterExecution(
            plan=plan,
            research_result=research_result,
            chapter=chapter,
            review_result=review_result,
            audit_report=audit_report,
            approval=approval,
        )

        self.executions[chapter_id] = execution
        return execution

    def _get_provider_name(self) -> ProviderName:
        """Validate the provider identity for checkpoint metadata."""

        name = getattr(self.provider, "provider_name", None)

        try:
            return ProviderName(name)
        except (ValueError, TypeError):
            raise ValueError(
                "The provider must expose provider_name as 'mock' or 'groq'."
            )

    @staticmethod
    def _validate_hashes(input_hash, configuration_hash):
        if not isinstance(input_hash, str) or not input_hash.strip():
            raise ValueError("A non-empty input_hash is required.")

        if (
            not isinstance(configuration_hash, str)
            or not configuration_hash.strip()
        ):
            raise ValueError("A non-empty configuration_hash is required.")

    def _restore_checkpointed_executions(
        self,
        checkpoint,
        execution_store: ChapterExecutionStore,
        catalog: list[ChapterPlan],
    ) -> None:
        """Restore every chapter committed by the last checkpoint."""

        if checkpoint.current_chapter is None:
            return

        chapter_ids = [plan.chapter_id for plan in catalog]

        if checkpoint.current_chapter not in chapter_ids:
            raise ValueError(
                "Checkpoint references a chapter outside the current catalog."
            )

        if checkpoint.completed_stage not in {
            "CHAPTER_COMPLETED",
            "ALL_CHAPTERS_COMPLETED",
        }:
            raise ValueError(
                "Checkpoint does not represent a completed chapter."
            )

        last_index = chapter_ids.index(checkpoint.current_chapter)

        for plan in catalog[: last_index + 1]:
            execution = execution_store.load(plan.chapter_id)

            if execution.chapter.sequence != plan.sequence:
                raise ValueError(
                    f"Saved sequence mismatch for {plan.chapter_id}."
                )

            if execution.chapter.title != plan.title:
                raise ValueError(
                    f"Saved title mismatch for {plan.chapter_id}."
                )

            self.executions[plan.chapter_id] = execution

    def run_all(
        self,
        policy_flags_by_chapter: dict[str, list[str]] | None = None,
        required_escalation_by_chapter: dict[str, list[str]] | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        input_hash: str | None = None,
        configuration_hash: str | None = None,
        resume: bool = False,
    ) -> list[ChapterExecution]:
        """
        Process all chapters, optionally saving and restoring checkpoints.

        Hashes must be calculated by the caller from the input documents
        and effective pipeline configuration.
        """

        policy_flags_by_chapter = policy_flags_by_chapter or {}
        required_escalation_by_chapter = (
            required_escalation_by_chapter or {}
        )

        catalog = get_chapter_catalog()

        # Preserve the original non-checkpointed execution behaviour.
        if checkpoint_manager is None:
            if resume:
                raise ValueError(
                    "A checkpoint manager is required when resume=True."
                )

            results = []

            for catalog_plan in catalog:
                result = self.run_chapter(
                    catalog_plan=catalog_plan,
                    policy_flags=policy_flags_by_chapter.get(
                        catalog_plan.chapter_id
                    ),
                    required_escalation_elements=(
                        required_escalation_by_chapter.get(
                            catalog_plan.chapter_id
                        )
                    ),
                )
                results.append(result)

            return results

        # Checkpoint mode requires verifiable input and configuration hashes.
        self._validate_hashes(input_hash, configuration_hash)

        if self.executions:
            raise ValueError(
                "Checkpoint mode requires a fresh pipeline instance."
            )

        provider_name = self._get_provider_name()

        checkpoint_path = Path(
            checkpoint_manager.checkpoint_path
        ).resolve()

        checkpoint_exists = checkpoint_path.exists()

        if checkpoint_exists and not resume:
            raise FileExistsError(
                "A checkpoint already exists. Use resume=True or "
                "select a new checkpoint path."
            )

        if resume and not checkpoint_exists:
            raise FileNotFoundError(
                "Cannot resume: no checkpoint file was found."
            )

        if resume:
            checkpoint = checkpoint_manager.load()

            if checkpoint is None:
                raise ValueError("The checkpoint could not be loaded.")

            if checkpoint.input_hash != input_hash:
                raise ValueError(
                    "Input hash mismatch. Source documents have changed. "
                    "Refusing to resume."
                )

            if checkpoint.configuration_hash != configuration_hash:
                raise ValueError(
                    "Configuration hash mismatch. Pipeline settings "
                    "have changed. Refusing to resume."
                )

            if checkpoint.provider != provider_name:
                raise ValueError(
                    "Provider mismatch. Refusing to resume with a "
                    "different provider."
                )

            if checkpoint.output_path is None:
                raise ValueError(
                    "Checkpoint does not contain a snapshot directory."
                )

            execution_store = ChapterExecutionStore(
                checkpoint.output_path
            )

            self._restore_checkpointed_executions(
                checkpoint=checkpoint,
                execution_store=execution_store,
                catalog=catalog,
            )

        else:
            execution_directory = (
                checkpoint_path.parent / "chapter_executions"
            )

            if execution_directory.exists() and any(
                execution_directory.iterdir()
            ):
                raise FileExistsError(
                    "Existing chapter snapshots were found. "
                    "Use a fresh checkpoint directory."
                )

            execution_store = ChapterExecutionStore(
                execution_directory
            )

        # Set for both fresh and resumed runs so decisions are persisted.
        self.execution_store = execution_store

        # Process only chapters not restored from a committed checkpoint.
        for catalog_plan in catalog:
            chapter_id = catalog_plan.chapter_id

            if chapter_id in self.executions:
                continue

            result = self.run_chapter(
                catalog_plan=catalog_plan,
                policy_flags=policy_flags_by_chapter.get(chapter_id),
                required_escalation_elements=(
                    required_escalation_by_chapter.get(chapter_id)
                ),
            )

            # Save the complete result before committing the checkpoint.
            execution_store.save(result)

            is_last_chapter = (
                chapter_id == catalog[-1].chapter_id
            )

            checkpoint = checkpoint_manager.create_checkpoint(
                input_hash=input_hash,
                configuration_hash=configuration_hash,
                provider=provider_name,
                current_chapter=chapter_id,
                completed_stage=(
                    "ALL_CHAPTERS_COMPLETED"
                    if is_last_chapter
                    else "CHAPTER_COMPLETED"
                ),
                status=(
                    PipelineStatus.COMPLETED
                    if is_last_chapter
                    else PipelineStatus.PARTIAL
                ),
                output_path=str(execution_store.storage_dir),
            )

            checkpoint_manager.save(checkpoint)

        return [
            self.executions[plan.chapter_id]
            for plan in catalog
        ]

    def get_execution(self, chapter_id: str) -> ChapterExecution:
        """Return the stored execution for a chapter."""

        if chapter_id not in self.executions:
            raise KeyError(f"No execution found for {chapter_id}.")

        return self.executions[chapter_id]

    def record_human_decision(
        self,
        chapter_id: str,
        decision: str,
        reviewer: str,
        comments: str = "",
    ) -> ApprovalResult:
        """Record and persist a human decision for a stored chapter."""

        execution = self.get_execution(chapter_id)

        if not execution.approval.is_pending:
            raise ValueError(
                f"{chapter_id} already has a final approval decision."
            )

        if decision not in {"approve", "reject"}:
            raise ValueError(
                "Human decision must be 'approve' or 'reject'."
            )

        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError("A reviewer name is required.")

        approval = self.approval_agent.record_decision(
            audit_report=execution.audit_report,
            decision=decision,
            reviewer=reviewer,
            comments=comments,
        )

        previous_approval = execution.approval
        execution.approval = approval

        # Persist the decision when checkpoint storage is enabled.
        if self.execution_store is not None:
            try:
                self.execution_store.save(execution)
            except Exception:
                # Roll back the in-memory decision if persistence fails.
                execution.approval = previous_approval
                raise

        return approval

    def summary(self) -> dict[str, Any]:
        """Return a concise status summary of processed chapters."""

        results = list(self.executions.values())

        return {
            "chapters_processed": len(results),
            "chapters": [
                {
                    "chapter_id": item.chapter.chapter_id,
                    "title": item.chapter.title,
                    "score": item.audit_report.total_score,
                    "audit_decision": item.audit_report.decision.value,
                    "approval_status": item.approval.approval_status,
                    "export_authorized": item.approval.export_authorized,
                }
                for item in results
            ],
            "human_approval_required": True,
        }
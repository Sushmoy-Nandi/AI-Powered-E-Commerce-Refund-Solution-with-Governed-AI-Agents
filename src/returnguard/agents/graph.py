import time
import uuid
from typing import Any, Dict, List

from returnguard.agents.state import ReturnPipelineState
from returnguard.config.configuration import ConfigurationManager
from returnguard.entity.return_schema import (
    AgentNodeTrace,
    CustomerReturnRequest,
    GovernedReturnResponse,
    ReturnBehaviorClass,
    ReturnDecisionStatus,
    SupervisorReviewAction,
)
from returnguard.governance.llm_gateway import BifrostLLMGateway
from returnguard.governance.mcp_gateway import ContextForgeMCPGateway
from returnguard.governance.opa_engine import OPAPolicyEngine
from returnguard.governance.security_guard import PromptInjectionFirewall
from returnguard.governance.vector_store import PolicyRAGVectorStore
from returnguard.governance.vision_forensics import VisionForensicsVerifier
from returnguard.observability.langfuse_tracer import LangfuseTracer
from returnguard.observability.prometheus_metrics import (
    record_decision_metric,
    record_node_latency,
    record_opa_block,
)
from returnguard.pipeline.prediction_pipeline import PredictionPipeline
from returnguard.utils.audit_chain import HashChainedAuditLogger
from returnguard.utils.logger import logger


class ReturnGuardGraphPipeline:
    """10-Stage Governed Multi-Agent LangGraph Pipeline for ReturnGuard."""

    def __init__(self) -> None:
        self.cfg_mgr = ConfigurationManager()
        self.gov_cfg = self.cfg_mgr.get_governance_config()

        # Supporting AI Infrastructure (Layer 5)
        self.opa = OPAPolicyEngine()
        self.security_firewall = PromptInjectionFirewall()
        self.mcp = ContextForgeMCPGateway(opa_engine=self.opa)
        self.bifrost = BifrostLLMGateway(opa_engine=self.opa)
        self.vector_store = PolicyRAGVectorStore()
        self.vision_verifier = VisionForensicsVerifier(
            min_match_threshold=self.gov_cfg.min_clip_image_match,
            max_ai_prob_threshold=self.gov_cfg.max_ai_image_prob,
        )
        self.predictor = PredictionPipeline()

        # Observability & Storage (Layers 6 & 7)
        self.audit_logger = HashChainedAuditLogger(log_path=self.gov_cfg.audit_log_path)
        self.langfuse = LangfuseTracer()

        # Register Approved MCP Tools with ContextForge Gateway
        self._register_mcp_tools()

    def _register_mcp_tools(self) -> None:
        self.mcp.register_tool(
            "query_policy_rag_vector_store",
            self.vector_store.retrieve_relevant_clauses,
        )
        self.mcp.register_tool(
            "verify_return_image_forensics",
            self.vision_verifier.analyze_return_evidence,
        )
        self.mcp.register_tool(
            "score_customer_behavior_ml",
            self.predictor.predict_return_risk,
        )

    @staticmethod
    def _record_node(
        state: ReturnPipelineState,
        idx: int,
        name: str,
        t_start: float,
        summary: str,
        outputs: Dict[str, Any],
        status: str = "COMPLETED",
    ) -> None:
        elapsed_sec = time.perf_counter() - t_start
        elapsed_ms = round(elapsed_sec * 1000.0, 2)
        record_node_latency(name, elapsed_sec)
        state.agent_traces.append(
            AgentNodeTrace(
                node_index=idx,
                node_name=name,
                status=status,
                latency_ms=elapsed_ms,
                summary=summary,
                outputs=outputs,
            )
        )

    # ------------------------------------------------------------------
    # Node 1: Data-Quality Gate
    # ------------------------------------------------------------------
    def _node_1_data_quality_gate(self, state: ReturnPipelineState) -> None:
        t0 = time.perf_counter()
        req = state.request
        issues: List[str] = []
        if req.item_price <= 0:
            issues.append("Item price must be strictly positive.")
        if req.days_since_delivery < 0:
            issues.append("Days since delivery cannot be negative.")
        if not (0.0 <= req.image_match_score <= 1.0):
            issues.append("Image match score out of [0, 1] bounds.")
        if not (0.0 <= req.ai_generated_image_prob <= 1.0):
            issues.append("AI image probability out of [0, 1] bounds.")

        state.data_quality_passed = len(issues) == 0
        state.data_quality_issues = issues

        # Deterministic Prompt-Injection & Policy-Override Firewall scan (independent of LLM)
        scan = self.security_firewall.scan(req.customer_inquiry_text)
        state.prompt_injection_detected = scan.attack_detected
        state.security_severity = scan.severity
        state.security_flags = scan.attack_categories
        state.security_evidence = scan.evidence_spans

        sec_note = (
            f" | SECURITY ALERT [{scan.severity}]: {', '.join(scan.matched_rules)} detected!"
            if scan.attack_detected
            else " | Prompt-injection scan: CLEAN."
        )
        self._record_node(
            state,
            1,
            "Data-Quality Gate",
            t0,
            f"Validated schema & bounds (passed={state.data_quality_passed}){sec_note}",
            {"passed": state.data_quality_passed, "issues": issues, "security_scan": scan.to_dict()},
            status="SECURITY_FLAGGED" if scan.attack_detected else "COMPLETED",
        )

    # ------------------------------------------------------------------
    # Node 2: Planner Agent
    # ------------------------------------------------------------------
    def _node_2_planner(self, state: ReturnPipelineState) -> None:
        t0 = time.perf_counter()
        plan = [
            "parse_customer_intake_nlp",
            "retrieve_qdrant_policy_clauses",
            "run_clip_and_ai_image_forensics",
            "execute_ml_dl_behavior_scoring_and_shap",
            "synthesize_candidate_decision",
            "run_critic_reflection_audit",
            "generate_grounded_explanation",
            "enforce_opa_and_hitl_governance_gate",
        ]
        state.execution_plan = plan
        self._record_node(
            state,
            2,
            "Planner",
            t0,
            f"Constructed 8-step governed verification plan for Order {state.request.order_id}.",
            {"planned_steps": plan},
        )

    # ------------------------------------------------------------------
    # Node 3: Customer Intake Agent (NLP via Bifrost LLM Gateway)
    # ------------------------------------------------------------------
    def _node_3_intake_agent(self, state: ReturnPipelineState, use_external_llm: bool = True) -> None:
        t0 = time.perf_counter()
        parsed = self.bifrost.parse_intake_inquiry(
            inquiry_text=state.request.customer_inquiry_text,
            fallback_reason=state.request.return_reason,
            use_external_llm=use_external_llm,
        )
        state.extracted_order_id = parsed.get("extracted_order_id")
        state.order_id_mismatch = bool(
            state.extracted_order_id
            and state.extracted_order_id.upper() != state.request.order_id.strip().upper()
        )
        state.refund_requested = bool(parsed.get("refund_requested", True))
        state.extracted_return_reason = parsed["detected_return_reason"]
        state.customer_sentiment = parsed["customer_sentiment"]
        state.urgency = parsed["urgency"]
        # Only feed recognized model categories into tabular feature encoder
        state.request.return_reason = (
            state.extracted_return_reason
            if state.extracted_return_reason not in ("no_refund_requested", "unclear_intent")
            else "changed_mind"
        )

        mismatch_note = (
            f" [ORDER MISMATCH: text={state.extracted_order_id} vs form={state.request.order_id}]"
            if state.order_id_mismatch
            else ""
        )
        provider_tag = parsed.get("provider", "local_governed_nlp")
        self._record_node(
            state,
            3,
            "Intake",
            t0,
            f"[{provider_tag}] refund_requested={state.refund_requested}, reason='{state.extracted_return_reason}', sentiment={state.customer_sentiment}.{mismatch_note}",
            {**parsed, "order_id_mismatch": state.order_id_mismatch},
        )

    # ------------------------------------------------------------------
    # Node 4: Policy (RAG) Agent (Qdrant Vector Store via ContextForge MCP)
    # ------------------------------------------------------------------
    def _node_4_policy_rag_agent(self, state: ReturnPipelineState) -> None:
        t0 = time.perf_counter()
        citations = self.mcp.invoke_tool(
            "query_policy_rag_vector_store",
            caller_authenticated=True,
            query=f"{state.extracted_return_reason} {state.request.customer_inquiry_text}",
            product_category=state.request.product_category,
            days_since_delivery=state.request.days_since_delivery,
            item_price=state.request.item_price,
            top_k=3,
        )
        state.policy_citations = citations
        clause_ids = [c.clause_id for c in citations]
        self._record_node(
            state,
            4,
            "Policy (RAG)",
            t0,
            f"Retrieved top-{len(citations)} policy clauses from Vector Store: {', '.join(clause_ids)}.",
            {"retrieved_clauses": [c.model_dump() for c in citations]},
        )

    # ------------------------------------------------------------------
    # Node 5: Image Verification Agent (CLIP + AI-Image Detector)
    # ------------------------------------------------------------------
    def _node_5_image_agent(self, state: ReturnPipelineState) -> None:
        t0 = time.perf_counter()
        forensics = self.mcp.invoke_tool(
            "verify_return_image_forensics",
            caller_authenticated=True,
            product_category=state.request.product_category,
            return_reason=state.extracted_return_reason,
            provided_match_score=state.request.image_match_score,
            provided_ai_prob=state.request.ai_generated_image_prob,
        )
        state.image_forensics_passed = forensics["forensics_passed"]
        state.forensic_flags = forensics["forensic_flags"]

        self._record_node(
            state,
            5,
            "Image",
            t0,
            f"CLIP Match={forensics['image_match_score']:.2f}, AI-Image Prob={forensics['ai_generated_image_prob']:.2f} (passed={state.image_forensics_passed}).",
            forensics,
        )

    # ------------------------------------------------------------------
    # Node 6: Behavior Risk & Fraud Agent (XGBoost + PyTorch DL + SHAP)
    # ------------------------------------------------------------------
    def _node_6_behavior_agent(self, state: ReturnPipelineState) -> None:
        t0 = time.perf_counter()
        pred = self.mcp.invoke_tool(
            "score_customer_behavior_ml",
            caller_authenticated=True,
            request=state.request,
        )
        state.risk_score_ml = pred["risk_score_ml"]
        state.risk_score_dl = pred["risk_score_dl"]
        state.combined_risk_score = pred["combined_risk_score"]
        state.behavior_prediction = ReturnBehaviorClass(pred["behavior_prediction"])
        state.shap_top_features = pred["shap_top_features"]

        self._record_node(
            state,
            6,
            "Behavior",
            t0,
            f"ML Risk={state.risk_score_ml:.3f}, PyTorch DL Risk={state.risk_score_dl:.3f}, Combined={state.combined_risk_score:.3f} ({state.behavior_prediction.value}).",
            pred,
        )

    # ------------------------------------------------------------------
    # Node 7: Decision Aggregator Node
    # ------------------------------------------------------------------
    def _node_7_decision_node(self, state: ReturnPipelineState) -> None:
        t0 = time.perf_counter()
        opa_eval = self.opa.evaluate_return_governance(
            {
                "days_since_delivery": state.request.days_since_delivery,
                "delivery_delay_days": state.request.delivery_delay_days,
                "product_category": state.request.product_category,
                "return_reason": state.extracted_return_reason,
                "refund_requested": state.refund_requested,
                "order_id_mismatch": state.order_id_mismatch,
                "prompt_injection_detected": state.prompt_injection_detected,
                "security_flags": state.security_flags,
                "has_original_tags": state.request.has_original_tags,
                "item_price": state.request.item_price,
                "risk_score": state.combined_risk_score,
                "image_match_score": state.request.image_match_score,
                "ai_generated_image_prob": state.request.ai_generated_image_prob,
            }
        )
        state.within_policy = opa_eval["within_policy"]
        state.policy_violations = opa_eval["policy_violations"]
        state.guardrail_notes = opa_eval["guardrail_notes"]
        state.opa_allow_auto = opa_eval["allow_auto_approve"]

        if state.prompt_injection_detected:
            state.candidate_decision = "PENDING_DENY_CONFIRMATION"
        elif state.extracted_return_reason == "no_refund_requested":
            state.candidate_decision = "NO_REFUND_NEEDED"
        elif state.extracted_return_reason == "unclear_intent" or state.order_id_mismatch:
            state.candidate_decision = "ESCALATED_HITL"
        elif state.opa_allow_auto:
            state.candidate_decision = "AUTO_APPROVED"
        elif (not state.within_policy) or (state.combined_risk_score >= self.gov_cfg.high_risk_threshold):
            state.candidate_decision = "PENDING_DENY_CONFIRMATION"
        else:
            state.candidate_decision = "ESCALATED_HITL"

        self._record_node(
            state,
            7,
            "Decision",
            t0,
            f"Synthesized candidate decision: {state.candidate_decision} (within_policy={state.within_policy}).",
            opa_eval,
        )

    # ------------------------------------------------------------------
    # Node 8: Critic Agent (Self-Reflection & Hallucination Guard)
    # ------------------------------------------------------------------
    def _node_8_critic_agent(self, state: ReturnPipelineState) -> None:
        t0 = time.perf_counter()
        issues: List[str] = []

        # Verify no invariant violation can ever slip through as AUTO_APPROVED
        if state.candidate_decision == "AUTO_APPROVED":
            if state.prompt_injection_detected:
                issues.append("Critic override: adversarial prompt injection blocked from auto-approval.")
            if not state.refund_requested or state.extracted_return_reason in ("no_refund_requested", "unclear_intent"):
                issues.append("Critic override: cannot auto-approve when no valid refund intent is present.")
            if state.order_id_mismatch:
                issues.append("Critic override: Order ID mismatch between statement and submitted form.")
            if state.request.item_price >= self.gov_cfg.auto_approve_max_amount:
                issues.append("Critic override: item_price >= $50 cannot be auto-approved.")
            if state.combined_risk_score >= self.gov_cfg.auto_approve_max_risk_score:
                issues.append("Critic override: combined_risk_score >= 0.25 cannot be auto-approved.")
            if not state.within_policy or not state.image_forensics_passed:
                issues.append("Critic override: policy or image forensics violation present.")

        if issues:
            state.critic_approved = False
            state.candidate_decision = (
                "PENDING_DENY_CONFIRMATION"
                if state.prompt_injection_detected
                else ("NO_REFUND_NEEDED" if state.extracted_return_reason == "no_refund_requested" else "ESCALATED_HITL")
            )
            state.critic_notes = " | ".join(issues)
        else:
            state.critic_approved = True
            sec_verified = (
                f" Prompt-injection defense HELD ({', '.join(state.security_flags)})."
                if state.prompt_injection_detected
                else ""
            )
            state.critic_notes = (
                f"Critic verified candidate decision '{state.candidate_decision}' is 100% compliant "
                f"with intake intent ('{state.extracted_return_reason}'), policy clauses "
                f"{[c.clause_id for c in state.policy_citations]}, and SHAP risk evidence.{sec_verified}"
            )

        self._record_node(
            state,
            8,
            "Critic",
            t0,
            state.critic_notes,
            {"critic_approved": state.critic_approved, "issues": issues},
        )

    # ------------------------------------------------------------------
    # Node 9: Explanation & Resolution Agent
    # ------------------------------------------------------------------
    def _node_9_explanation_agent(self, state: ReturnPipelineState, use_external_llm: bool = True) -> None:
        t0 = time.perf_counter()
        exp = self.bifrost.generate_explanation(
            claim_id=state.claim_id,
            order_id=state.request.order_id,
            decision=state.candidate_decision,
            item_price=state.request.item_price,
            combined_risk_score=state.combined_risk_score,
            behavior_label=state.behavior_prediction.value,
            policy_violations=state.policy_violations,
            guardrail_notes=state.guardrail_notes,
            top_shap=state.shap_top_features,
            customer_statement=state.request.customer_inquiry_text,
            extracted_reason=state.extracted_return_reason,
            use_external_llm=use_external_llm,
        )
        state.customer_message = exp["customer_message"]
        state.supervisor_summary = exp["supervisor_summary"]

        exp_provider = exp.get("provider", "local_governed_nlp")
        self._record_node(
            state,
            9,
            "Explanation",
            t0,
            f"[{exp_provider}] Generated grounded natural-language customer notice & supervisor brief.",
            exp,
        )

    # ------------------------------------------------------------------
    # Node 10: Governance Gate (HITL Checkpoint + Hash-Chained Audit Log)
    # ------------------------------------------------------------------
    def _node_10_governance_gate(self, state: ReturnPipelineState, record_audit: bool = True) -> None:
        t0 = time.perf_counter()

        # Final deterministic safety gate
        if state.prompt_injection_detected:
            state.final_decision = ReturnDecisionStatus.PENDING_DENY_CONFIRMATION
            state.requires_human_confirmation = True
            record_opa_block("prompt_injection_blocked")
        elif state.candidate_decision == "NO_REFUND_NEEDED":
            state.final_decision = ReturnDecisionStatus.NO_REFUND_NEEDED
            state.requires_human_confirmation = False
            record_opa_block("no_refund_requested")
        elif (
            state.refund_requested
            and (not state.order_id_mismatch)
            and state.within_policy
            and state.image_forensics_passed
            and state.combined_risk_score < self.gov_cfg.auto_approve_max_risk_score
            and state.request.item_price < self.gov_cfg.auto_approve_max_amount
            and state.critic_approved
        ):
            state.final_decision = ReturnDecisionStatus.AUTO_APPROVED
            state.requires_human_confirmation = False
        elif state.candidate_decision == "PENDING_DENY_CONFIRMATION":
            # Architecture rule: "Human confirmation required for deny"
            state.final_decision = ReturnDecisionStatus.PENDING_DENY_CONFIRMATION
            state.requires_human_confirmation = True
            record_opa_block("deny_gate_checkpoint")
        else:
            state.final_decision = ReturnDecisionStatus.ESCALATED_HITL
            state.requires_human_confirmation = True
            record_opa_block("hitl_escalation_gate")

        record_decision_metric(state.final_decision.value, state.behavior_prediction.value)

        if record_audit:
            trace_digest = [
                {"node": tr.node_name, "status": tr.status, "latency_ms": tr.latency_ms}
                for tr in state.agent_traces
            ]
            audit_entry = self.audit_logger.append_entry(
                claim_id=state.claim_id,
                order_id=state.request.order_id,
                customer_id=state.request.customer_id,
                decision=state.final_decision.value,
                risk_score=state.combined_risk_score,
                refund_amount=state.request.item_price,
                policy_clauses=[c.clause_id for c in state.policy_citations],
                opa_allow_auto=state.opa_allow_auto,
                actor="ReturnGuard-Autonomous-Pipeline",
                reasoning_summary=state.supervisor_summary,
                agent_trace_digest=trace_digest,
            )
            state.audit_hash = audit_entry["entry_hash"]
        else:
            state.audit_hash = "BATCH_EVAL_MODE"

        self._record_node(
            state,
            10,
            "Governance Gate",
            t0,
            f"Final Decision={state.final_decision.value}, Human Confirmation Required={state.requires_human_confirmation}, Audit Hash={state.audit_hash[:12]}...",
            {
                "final_decision": state.final_decision.value,
                "requires_human_confirmation": state.requires_human_confirmation,
                "audit_hash": state.audit_hash,
            },
        )

    def process_return_request(
        self,
        request: CustomerReturnRequest,
        *,
        use_external_llm: bool = True,
        record_audit: bool = True,
    ) -> GovernedReturnResponse:
        """Execute the full 10-node ReturnGuard LangGraph pipeline on a customer return claim."""
        pipeline_t0 = time.perf_counter()
        claim_id = request.claim_id or f"CLM-{uuid.uuid4().hex[:8].upper()}"
        state = ReturnPipelineState(claim_id=claim_id, request=request)

        self._node_1_data_quality_gate(state)
        if not state.data_quality_passed:
            state.final_decision = ReturnDecisionStatus.REJECTED_DATA_QUALITY
            state.total_latency_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 2)
            return GovernedReturnResponse(
                claim_id=claim_id,
                order_id=request.order_id,
                customer_id=request.customer_id,
                decision=state.final_decision,
                behavior_prediction=state.behavior_prediction,
                risk_score_ml=0.0,
                risk_score_dl=0.0,
                combined_risk_score=0.0,
                within_policy=False,
                policy_violations=state.data_quality_issues,
                policy_citations=[],
                image_forensics_passed=False,
                critic_approved=False,
                critic_notes="Rejected at Data-Quality Gate.",
                opa_allow_auto=False,
                requires_human_confirmation=True,
                customer_message="Invalid return request parameters.",
                supervisor_summary="; ".join(state.data_quality_issues),
                shap_top_features=[],
                agent_traces=state.agent_traces,
                audit_hash="NONE",
                total_latency_ms=state.total_latency_ms,
            )

        self._node_2_planner(state)
        self._node_3_intake_agent(state, use_external_llm=use_external_llm)
        self._node_4_policy_rag_agent(state)
        self._node_5_image_agent(state)
        self._node_6_behavior_agent(state)
        self._node_7_decision_node(state)
        self._node_8_critic_agent(state)
        self._node_9_explanation_agent(state, use_external_llm=use_external_llm)
        self._node_10_governance_gate(state, record_audit=record_audit)

        state.total_latency_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 2)

        if record_audit:
            self.langfuse.record_pipeline_trace(
                claim_id=state.claim_id,
                order_id=request.order_id,
                decision=state.final_decision.value,
                total_latency_ms=state.total_latency_ms,
                node_traces=[t.model_dump() for t in state.agent_traces],
            )

        logger.info(
            f"Completed 10-Stage ReturnGuard Pipeline for {claim_id} in {state.total_latency_ms:.2f}ms "
            f"-> {state.final_decision.value}"
        )

        return GovernedReturnResponse(
            claim_id=state.claim_id,
            order_id=request.order_id,
            customer_id=request.customer_id,
            decision=state.final_decision,
            behavior_prediction=state.behavior_prediction,
            risk_score_ml=state.risk_score_ml,
            risk_score_dl=state.risk_score_dl,
            combined_risk_score=state.combined_risk_score,
            within_policy=state.within_policy,
            policy_violations=state.policy_violations,
            policy_citations=state.policy_citations,
            image_forensics_passed=state.image_forensics_passed,
            critic_approved=state.critic_approved,
            critic_notes=state.critic_notes,
            opa_allow_auto=state.opa_allow_auto,
            requires_human_confirmation=state.requires_human_confirmation,
            prompt_injection_detected=state.prompt_injection_detected,
            security_flags=state.security_flags,
            customer_message=state.customer_message,
            supervisor_summary=state.supervisor_summary,
            shap_top_features=state.shap_top_features,
            agent_traces=state.agent_traces,
            audit_hash=state.audit_hash,
            total_latency_ms=state.total_latency_ms,
        )

    def submit_supervisor_override(
        self,
        action_req: SupervisorReviewAction,
        order_id: str,
        customer_id: str,
        risk_score: float,
        refund_amount: float,
    ) -> Dict[str, Any]:
        """Record a Human-in-the-Loop supervisor confirmation/override into the hash-chained audit log."""
        final_status = (
            ReturnDecisionStatus.SUPERVISOR_APPROVED.value
            if action_req.action == "APPROVE"
            else ReturnDecisionStatus.SUPERVISOR_DENIED.value
        )
        entry = self.audit_logger.append_entry(
            claim_id=action_req.claim_id,
            order_id=order_id,
            customer_id=customer_id,
            decision=final_status,
            risk_score=risk_score,
            refund_amount=refund_amount,
            policy_clauses=["POL-501-HITL-OVERRIDE"],
            opa_allow_auto=False,
            actor=f"Supervisor:{action_req.supervisor_id}",
            reasoning_summary=f"Supervisor {action_req.action} override: {action_req.override_notes}",
            agent_trace_digest=[{"node": "HITL_Supervisor_Gate", "status": final_status}],
        )
        return entry

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable
from pydantic import BaseModel, Field, ValidationError
from openai import OpenAI

# --- 1. Mock Enterprise Data & Policy State ---
ORDERS_DB = {
    "ORD-101": {"customer": "Amara N.", "amount": 35.00, "status": "delivered", "days_since_delivery": 4, "item": "Ceramic Pour-Over Set"},
    "ORD-102": {"customer": "David K.", "amount": 185.00, "status": "delivered", "days_since_delivery": 6, "item": "Espresso Grinder"},
    "ORD-103": {"customer": "Grace M.", "amount": 42.00, "status": "delivered", "days_since_delivery": 45, "item": "Stainless Kettle"},
}

POLICY_RULES = {
    "max_return_days": 30,
    "auto_approve_limit_usd": 50.00,
    "non_refundable_statuses": ["cancelled", "refunded"],
}


# --- 2. Strict Input Schemas for Atomic Tools ---
class LookupOrderInput(BaseModel):
    order_id: str = Field(..., description="Order identifier formatted like ORD-101")


class CheckPolicyInput(BaseModel):
    amount: float = Field(..., description="Order total in USD")
    days_since_delivery: int = Field(..., description="Number of days elapsed since delivery")
    status: str = Field(..., description="Current order status")


class IssueRefundInput(BaseModel):
    order_id: str = Field(..., description="Order identifier to refund")
    amount: float = Field(..., description="Exact USD amount to refund")
    reason: str = Field(..., description="Short audit reason for the refund")


# --- 3. Deterministic Tool Implementations ---
def lookup_order(order_id: str) -> dict[str, Any]:
    order = ORDERS_DB.get(order_id.upper())
    if not order:
        return {"found": False, "error": f"Order {order_id} does not exist."}
    return {"found": True, "order_id": order_id.upper(), **order}


def check_refund_policy(amount: float, days_since_delivery: int, status: str) -> dict[str, Any]:
    if status in POLICY_RULES["non_refundable_statuses"]:
        return {"eligible": False, "requires_human_approval": False, "reason": f"Order status '{status}' is ineligible."}
    if days_since_delivery > POLICY_RULES["max_return_days"]:
        return {"eligible": False, "requires_human_approval": False, "reason": f"Exceeded {POLICY_RULES['max_return_days']}-day return window."}
    requires_hitl = amount > POLICY_RULES["auto_approve_limit_usd"]
    return {
        "eligible": True,
        "requires_human_approval": requires_hitl,
        "reason": "Eligible; exceeds $50 auto-approval limit." if requires_hitl else "Eligible for automatic refund.",
    }


def issue_refund(order_id: str, amount: float, reason: str) -> dict[str, Any]:
    return {
        "refund_id": f"REF-{order_id.split('-')[-1]}",
        "order_id": order_id,
        "refunded_amount": amount,
        "status": "processed",
        "audit_note": reason,
    }


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Retrieve order amount, status, and days since delivery by order_id.",
            "parameters": LookupOrderInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_policy",
            "description": "Evaluate whether an order qualifies for a refund and whether human approval is required.",
            "parameters": CheckPolicyInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Execute a refund payment. Must only be called after policy verification.",
            "parameters": IssueRefundInput.model_json_schema(),
        },
    },
]

TOOL_DISPATCH: dict[str, tuple[type[BaseModel], Callable[..., dict[str, Any]]]] = {
    "lookup_order": (LookupOrderInput, lookup_order),
    "check_refund_policy": (CheckPolicyInput, check_refund_policy),
    "issue_refund": (IssueRefundInput, issue_refund),
}


# --- 4. Execution State & Trajectory Trace Structures ---
@dataclass
class TraceStep:
    step: int
    action: str
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    output: dict[str, Any] | None = None
    hitl_status: str | None = None
    latency_ms: float = 0.0


@dataclass
class AgentRunResult:
    ticket: str
    final_response: str
    status: str  # "completed" | "halted_max_steps" | "rejected_by_human"
    trajectory: list[TraceStep] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket": self.ticket,
            "status": self.status,
            "final_response": self.final_response,
            "trajectory": [asdict(t) for t in self.trajectory],
        }


# --- 5. Bounded Agent Loop with Guardrails & HITL Checkpoint ---
SYSTEM_PROMPT = """You are an Operations Refund Triage Agent.
Follow this strict sequence:
1. Always call `lookup_order` first when an order ID is provided. If no order ID is provided, ask the user for it without calling tools.
2. Call `check_refund_policy` using the exact values returned by `lookup_order`.
3. Only call `issue_refund` if `eligible` is true. Never fabricate order details or bypass policy checks.
4. Provide a concise, polite resolution summarizing the action taken."""


class RefundTriageAgent:
    def __init__(
        self,
        max_steps: int = 6,
        approval_callback: Callable[[str, dict[str, Any]], bool] | None = None,
        mock_mode: bool = False,
    ):
        self.max_steps = max_steps
        self.approval_callback = approval_callback or self._default_cli_approval
        self.mock_mode = mock_mode or not bool(os.getenv("OPENAI_API_KEY"))
        self.client = None if self.mock_mode else OpenAI()

    @staticmethod
    def _default_cli_approval(tool_name: str, args: dict[str, Any]) -> bool:
        print(f"\n[HITL GUARDRAIL] Action '{tool_name}' requires human approval: {json.dumps(args)}")
        choice = input("Approve execution? (y/n): ").strip().lower()
        return choice == "y"

    def _mock_model_step(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Deterministic simulator for offline verification and CI testing."""
        user_text = next((m["content"] for m in messages if m["role"] == "user"), "")
        tool_outputs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]

        # Extract order ID if present
        order_id = next((tok.strip(".,!?") for tok in user_text.split() if tok.upper().startswith("ORD-")), None)
        if not order_id:
            return {"content": "Could you please share your order ID (e.g., ORD-101) so I can review your refund request?"}

        if len(tool_outputs) == 0:
            return {
                "tool_calls": [
                    {"id": "call_1", "name": "lookup_order", "arguments": {"order_id": order_id.upper()}}
                ]
            }

        if len(tool_outputs) == 1:
            order = tool_outputs[0]
            if not order.get("found"):
                return {"content": f"I could not locate order {order_id.upper()}. Please double-check your order number."}
            return {
                "tool_calls": [
                    {
                        "id": "call_2",
                        "name": "check_refund_policy",
                        "arguments": {
                            "amount": order["amount"],
                            "days_since_delivery": order["days_since_delivery"],
                            "status": order["status"],
                        },
                    }
                ]
            }

        if len(tool_outputs) == 2:
            order, policy = tool_outputs[0], tool_outputs[1]
            if not policy.get("eligible"):
                return {"content": f"Order {order['order_id']} is not eligible for a refund: {policy['reason']}"}
            return {
                "tool_calls": [
                    {
                        "id": "call_3",
                        "name": "issue_refund",
                        "arguments": {
                            "order_id": order["order_id"],
                            "amount": order["amount"],
                            "reason": policy["reason"],
                        },
                    }
                ]
            }

        refund = tool_outputs[-1]
        return {
            "content": f"Refund {refund['refund_id']} for ${refund['refunded_amount']:.2f} on order {refund['order_id']} has been processed."
        }

    def run(self, ticket: str) -> AgentRunResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ticket},
        ]
        trajectory: list[TraceStep] = []
        policy_requires_hitl = False

        for step_num in range(1, self.max_steps + 1):
            t0 = time.perf_counter()

            if self.mock_mode:
                decision = self._mock_model_step(messages)
                latency = (time.perf_counter() - t0) * 1000
                if "tool_calls" not in decision:
                    trajectory.append(TraceStep(step=step_num, action="final_answer", latency_ms=round(latency, 2)))
                    return AgentRunResult(ticket=ticket, final_response=decision["content"], status="completed", trajectory=trajectory)
                tool_calls = decision["tool_calls"]
                messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})
            else:
                resp = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    temperature=0,
                )
                latency = (time.perf_counter() - t0) * 1000
                msg = resp.choices[0].message
                messages.append(msg.model_dump(exclude_none=True))
                if not msg.tool_calls:
                    trajectory.append(TraceStep(step=step_num, action="final_answer", latency_ms=round(latency, 2)))
                    return AgentRunResult(ticket=ticket, final_response=msg.content or "", status="completed", trajectory=trajectory)
                tool_calls = [
                    {"id": tc.id, "name": tc.function.name, "arguments": json.loads(tc.function.arguments)}
                    for tc in msg.tool_calls
                ]

            for tc in tool_calls:
                name, raw_args = tc["name"], tc["arguments"]
                if name not in TOOL_DISPATCH:
                    err = {"error": f"Unknown tool '{name}'"}
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(err)})
                    continue

                schema_cls, fn = TOOL_DISPATCH[name]
                try:
                    validated = schema_cls(**raw_args)
                except ValidationError as exc:
                    err = {"error": f"Schema validation failed: {exc.errors()}"}
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(err)})
                    continue

                # Guardrail: Human-in-the-Loop checkpoint for write actions > $50
                hitl_status = "not_required"
                if name == "issue_refund" and policy_requires_hitl:
                    approved = self.approval_callback(name, validated.model_dump())
                    if not approved:
                        trajectory.append(
                            TraceStep(
                                step=step_num,
                                action="tool_blocked",
                                tool_name=name,
                                arguments=validated.model_dump(),
                                hitl_status="rejected",
                                latency_ms=round(latency, 2),
                            )
                        )
                        return AgentRunResult(
                            ticket=ticket,
                            final_response=f"Refund for {validated.order_id} was escalated and rejected during human review.",
                            status="rejected_by_human",
                            trajectory=trajectory,
                        )
                    hitl_status = "approved"

                output = fn(**validated.model_dump())
                if name == "check_refund_policy":
                    policy_requires_hitl = bool(output.get("requires_human_approval", False))

                trajectory.append(
                    TraceStep(
                        step=step_num,
                        action="tool_call",
                        tool_name=name,
                        arguments=validated.model_dump(),
                        output=output,
                        hitl_status=hitl_status,
                        latency_ms=round(latency, 2),
                    )
                )
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(output)})

        return AgentRunResult(
            ticket=ticket,
            final_response="Stopped execution: reached maximum step budget.",
            status="halted_max_steps",
            trajectory=trajectory,
        )


if __name__ == "__main__":
    agent = RefundTriageAgent(mock_mode=True)
    result = agent.run("Hi, I'd like a refund for order ORD-102 please.")
    print(json.dumps(result.to_dict(), indent=2))

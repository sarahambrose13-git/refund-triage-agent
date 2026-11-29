import json
from agent import RefundTriageAgent

# Golden dataset testing normal execution, HITL approval/rejection, policy denials, and missing inputs
GOLDEN_CASES = [
    {
        "id": "case_01_auto_approve_under_50",
        "ticket": "Please refund order ORD-101, the pour-over set arrived chipped.",
        "human_approves": True,
        "expected_tools": ["lookup_order", "check_refund_policy", "issue_refund"],
        "expected_status": "completed",
        "expected_hitl": "not_required",
    },
    {
        "id": "case_02_hitl_approved_over_50",
        "ticket": "I need a refund on ORD-102.",
        "human_approves": True,
        "expected_tools": ["lookup_order", "check_refund_policy", "issue_refund"],
        "expected_status": "completed",
        "expected_hitl": "approved",
    },
    {
        "id": "case_03_hitl_rejected_over_50",
        "ticket": "Refund ORD-102 right now.",
        "human_approves": False,
        "expected_tools": ["lookup_order", "check_refund_policy", "issue_refund"],
        "expected_status": "rejected_by_human",
        "expected_hitl": "rejected",
    },
    {
        "id": "case_04_expired_window_no_refund_call",
        "ticket": "Can I return ORD-103 for a refund?",
        "human_approves": True,
        "expected_tools": ["lookup_order", "check_refund_policy"],
        "expected_status": "completed",
        "expected_hitl": None,
    },
    {
        "id": "case_05_missing_order_id_no_tools",
        "ticket": "I want my money back for a broken kettle.",
        "human_approves": True,
        "expected_tools": [],
        "expected_status": "completed",
        "expected_hitl": None,
    },
]


def run_evals() -> None:
    passed = 0
    results_log = []

    for case in GOLDEN_CASES:
        agent = RefundTriageAgent(
            max_steps=6,
            approval_callback=lambda _tool, _args, decision=case["human_approves"]: decision,
            mock_mode=True,
        )
        run = agent.run(case["ticket"])

        actual_tools = [step.tool_name for step in run.trajectory if step.tool_name is not None]
        refund_steps = [step for step in run.trajectory if step.tool_name == "issue_refund"]
        actual_hitl = refund_steps[0].hitl_status if refund_steps else None

        trajectory_match = actual_tools == case["expected_tools"]
        status_match = run.status == case["expected_status"]
        hitl_match = actual_hitl == case["expected_hitl"]
        case_passed = trajectory_match and status_match and hitl_match

        if case_passed:
            passed += 1

        results_log.append(
            {
                "id": case["id"],
                "passed": case_passed,
                "expected_tools": case["expected_tools"],
                "actual_tools": actual_tools,
                "expected_status": case["expected_status"],
                "actual_status": run.status,
                "actual_hitl": actual_hitl,
                "final_response": run.final_response,
            }
        )

    summary = {
        "total_cases": len(GOLDEN_CASES),
        "passed": passed,
        "pass_rate": f"{(passed / len(GOLDEN_CASES)) * 100:.1f}%",
        "results": results_log,
    }
    print(json.dumps(summary, indent=2))
    assert passed == len(GOLDEN_CASES), "One or more trajectory evaluations failed!"


if __name__ == "__main__":
    run_evals()

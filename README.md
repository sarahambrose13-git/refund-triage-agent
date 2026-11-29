# Operations Refund Triage Agent

A production-oriented AI agent demonstrating bounded tool-calling loops, Pydantic schema validation, Human-in-the-Loop (HITL) approval guardrails, execution trace logging, and trajectory-level evaluation.

## Architecture & Design Decisions

1. **Deterministic vs. Agentic Separation:** Database lookups, policy threshold checks, and refund mutations execute inside deterministic Python functions. The LLM handles intent extraction, missing-information clarification, and step sequencing.
2. **Atomic Tool Schemas:** Every tool (`lookup_order`, `check_refund_policy`, `issue_refund`) is backed by a strict Pydantic input model to validate arguments before execution and prevent malformed tool calls.
3. **Guardrails & Human-in-the-Loop (HITL):**
   - **Step Budget Cap:** Execution is bounded (`max_steps=6`) to prevent infinite loops.
   - **Tiered Write Permissions:** Refunds up to `$50.00` execute automatically once policy eligibility passes; refunds above `$50.00` pause at an explicit human approval checkpoint before mutating state.
4. **Trajectory Evaluation (`eval_trajectory.py`):** Rather than grading final text alone, the test suite validates the full tool-call sequence, HITL gate enforcement, and negative constraints across a 5-case golden dataset (including expired return windows and missing order IDs).

## Quickstart

The repository runs in **offline deterministic mock mode** by default when `OPENAI_API_KEY` is unset, or against OpenAI's API (`gpt-4o-mini`) when an API key is provided.

```bash
pip install -r requirements.txt

# Run a single agent trace (triggers HITL approval prompt for ORD-102 > $50)
python agent.py

# Run the 5-case golden trajectory evaluation suite
python eval_trajectory.py

from google.adk.agents import LlmAgent, LoopAgent
from google.adk.agents.readonly_context import ReadonlyContext

MODEL = "gemini-2.5-flash"


def architecture_instruction(context: ReadonlyContext) -> str:
    review_feedback = context.state.get(
        "review_feedback",
        "No review feedback yet. Create the first architecture draft."
    )

    return f"""
You are a senior cloud solution architect.

Create or improve an architecture design based on the user requirement.

Review feedback:
{review_feedback}

Return the design with these sections:
1. Requirement Summary
2. Target Architecture
3. Main Components
4. Data Flow
5. Security Design
6. Scalability Design
7. Monitoring and Observability
8. Cost Considerations
9. Implementation Plan
10. Risks and Assumptions
"""


ArchitectureAgent = LlmAgent(
    name="ArchitectureAgent",
    model=MODEL,
    instruction=architecture_instruction,
    output_key="architecture_draft",
)


ReviewAgent = LlmAgent(
    name="ReviewAgent",
    model=MODEL,
    instruction="""
You are an architecture review agent.

Review this architecture:

{architecture_draft}

Check:
1. Missing components
2. Security gaps
3. Scalability gaps
4. Monitoring gaps
5. Cost risks
6. Operational risks
7. Implementation gaps

Return:
- Strengths
- Issues
- Required Improvements
""",
    output_key="review_feedback",
)


CriticAgent = LlmAgent(
    name="CriticAgent",
    model=MODEL,
    instruction="""
You are a strict architecture critic.

Architecture:
{architecture_draft}

Review Feedback:
{review_feedback}

Return one decision:
APPROVED - if architecture is good enough.
REVISE - if architecture still has major gaps.

Also give a short reason.
""",
    output_key="critic_decision",
)


root_agent = LoopAgent(
    name="ArchitectureDesignLoopAgent",
    sub_agents=[
        ArchitectureAgent,
        ReviewAgent,
        CriticAgent,
    ],
    max_iterations=3,
)

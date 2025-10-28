from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

from langgraph.constants import END
from langgraph.graph import StateGraph
from langgraph.prebuilt import create_react_agent
from agents.prompts import planner_prompt, architect_prompt, coder_system_prompt
from agents.states import Plan, TaskPlan, CoderState
from agents.tools import write_file, read_file, get_current_directory, list_files, init_project_root
import json
from typing import AsyncIterator

_ = load_dotenv()


init_project_root()

app = FastAPI()

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = ChatAnthropic(model='claude-sonnet-4-20250514')


class UserPromptRequest(BaseModel):
    prompt: str


def planner_agent(state: dict) -> dict:
    """Converts user prompt into a structured Plan."""
    user_prompt = state["user_prompt"]
    resp = llm.with_structured_output(Plan).invoke(
        planner_prompt(user_prompt)
    )
    if resp is None:
        raise ValueError("Planner did not return a valid response.")
    return {"plan": resp, "current_stage": "planning"}


def architect_agent(state: dict) -> dict:
    """Creates TaskPlan from Plan."""
    plan: Plan = state["plan"]
    resp = llm.with_structured_output(TaskPlan).invoke(
        architect_prompt(plan=plan.model_dump_json())
    )
    if resp is None:
        raise ValueError("Architect did not return a valid response.")

    return {"task_plan": resp, "current_stage": "architecture"}


def coder_agent(state: dict) -> dict:
    """LangGraph tool-using coder agent."""
    coder_state: CoderState = state.get("coder_state")
    task_plan: TaskPlan = state.get("task_plan")

    if coder_state is None:
        coder_state = CoderState(task_plan=task_plan, current_step_idx=0)

    steps = coder_state.task_plan.implementation_steps
    if coder_state.current_step_idx >= len(steps):
        return {"coder_state": coder_state, "status": "DONE", "current_stage": "completed"}

    current_task = steps[coder_state.current_step_idx]

    # Read existing content
    existing_content = read_file.invoke({"path": current_task.filepath})

    system_prompt = coder_system_prompt()
    user_prompt = (
        f"Task: {current_task.task_description}\n"
        f"File: {current_task.filepath}\n"
        f"Existing content:\n{existing_content}\n\n"
        "Use write_file(path, content) to save your changes. Write the COMPLETE file content."
    )

    coder_tools = [read_file, write_file, list_files, get_current_directory]
    react_agent = create_react_agent(llm, coder_tools)

    react_agent.invoke({
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    })

    coder_state.current_step_idx += 1

    return {
        "coder_state": coder_state,
        "current_stage": "coding",
        "current_file": current_task.filepath,
        "progress": f"{coder_state.current_step_idx}/{len(steps)}"
    }


# Build the graph
graph = StateGraph(dict)

graph.add_node("planner", planner_agent)
graph.add_node("architect", architect_agent)
graph.add_node("coder", coder_agent)

graph.add_edge("planner", "architect")
graph.add_edge("architect", "coder")
graph.add_conditional_edges(
    "coder",
    lambda s: "END" if s.get("status") == "DONE" else "coder",
    {"END": END, "coder": "coder"}
)

graph.set_entry_point("planner")
agent = graph.compile()


async def stream_agent_events(user_prompt: str) -> AsyncIterator[str]:
    """Stream agent execution events as SSE."""
    try:
        # Send initial event
        yield f"data: {json.dumps({'type': 'start', 'message': 'Starting project generation...'})}\n\n"

        async for event in agent.astream(
                {"user_prompt": user_prompt},
                {"recursion_limit": 100}
        ):
            # Process and format the event
            for node_name, node_output in event.items():
                event_data = {
                    "type": "node",
                    "node": node_name,
                    "data": {}
                }

                # Extract relevant information based on node
                if "current_stage" in node_output:
                    event_data["stage"] = node_output["current_stage"]

                if "plan" in node_output and node_output["plan"]:
                    plan = node_output["plan"]
                    event_data["data"] = {
                        "project_name": plan.name,
                        "description": plan.description,
                        "tech_stack": plan.techstack,
                        "features": plan.features,
                        "files": [{"path": f.path, "purpose": f.purpose} for f in plan.files]
                    }

                if "task_plan" in node_output and node_output["task_plan"]:
                    task_plan = node_output["task_plan"]
                    event_data["data"] = {
                        "total_steps": len(task_plan.implementation_steps),
                        "steps": [
                            {
                                "file": step.filepath,
                                "description": step.task_description
                            }
                            for step in task_plan.implementation_steps
                        ]
                    }

                if "current_file" in node_output:
                    event_data["data"]["current_file"] = node_output["current_file"]
                    event_data["data"]["progress"] = node_output.get("progress", "")

                if "status" in node_output and node_output["status"] == "DONE":
                    event_data["type"] = "complete"
                    event_data["message"] = "Project generation completed!"

                yield f"data: {json.dumps(event_data)}\n\n"

        # Send completion event
        yield f"data: {json.dumps({'type': 'done', 'message': 'All tasks completed successfully!'})}\n\n"

    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error during streaming: {error_details}")
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"


@app.post("/api/generate")
async def generate_project(request: UserPromptRequest):
    """Generate project with streaming updates."""
    return StreamingResponse(
        stream_agent_events(request.prompt),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.get("/health")
async def health():
    return {"status": "healthy", "message": "Loveable Clone API is running"}


@app.get("/")
async def root():
    return {
        "message": "Loveable Clone API",
        "endpoints": {
            "POST /api/generate": "Generate a project from a prompt",
            "GET /health": "Health check"
        }
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
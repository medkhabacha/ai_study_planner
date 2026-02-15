import streamlit as st
import os
from typing import TypedDict, Union
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

# ==========================================
# 1. Streamlit UI Configuration
# ==========================================
st.set_page_config(page_title="PFE Study Planner", page_icon="🎓", layout="wide")

st.title("🎓 Multi-Agent Study Planner (LangGraph)")
st.markdown("Enter your learning goal, and let the agents collaborate to build a validated roadmap.")

# Secure Sidebar for API Key
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("Enter your Gemini API Key:", type="password")

# ==========================================
# 2. Input Section
# ==========================================
default_goal = "Master sales forecasting and price optimization using the histovente dataset for my PFE in 4 weeks"
user_goal = st.text_area("What do you want to learn?", value=default_goal, height=100)

# ==========================================
# 3. Helper Functions
# ==========================================
def extract_text(content: Union[str, list]) -> str:
    """Safely extracts text from Gemini's response content, handling list or string formats."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Join text parts from a list of dicts or strings
        return " ".join([part.get("text", "") if isinstance(part, dict) else str(part) for part in content])
    return str(content)

# ==========================================
# 4. LangGraph Logic & Execution
# ==========================================
if st.button("🚀 Generate Study Plan", type="primary"):
    if not api_key:
        st.error("Please enter your Gemini API Key in the sidebar to proceed.")
    else:
        # Initialize LLM
        os.environ["GOOGLE_API_KEY"] = api_key
        llm = ChatGoogleGenerativeAI(
            model="gemini-3-flash-preview", # Updated to stable 2.0 Flash
            temperature=0.3
        )

        # --- STATE DEFINITION ---
        class PlanState(TypedDict):
            goal: str
            plan: str
            critique: str
            is_valid: bool
            iterations: int

        # --- AGENT FUNCTIONS ---
        def curriculum_agent(state: PlanState):
            prompt = f"Create a study roadmap for: {state['goal']}. Focus on modules and prerequisites."
            if state.get('critique'):
                prompt += f"\n\nIMPORTANT: The previous version was rejected. Fix this: {state['critique']}"
            
            response = llm.invoke(prompt)
            content = extract_text(response.content)
            
            current_iterations = state.get('iterations', 0)
            return {"plan": content, "iterations": current_iterations + 1}

        def time_agent(state: PlanState):
            prompt = f"Take this plan and add specific hours/days for each module:\n{state['plan']}"
            response = llm.invoke(prompt)
            content = extract_text(response.content)
            return {"plan": content}

        def critic_agent(state: PlanState):
            prompt = f"Is this study plan realistic? Reply 'VALID' if good, or 'INVALID' with reasons.\nPlan: {state['plan']}"
            response = llm.invoke(prompt)
            content = extract_text(response.content)
            
            # Check for VALID in a case-insensitive way
            is_valid = "VALID" in content.upper() and "INVALID" not in content.upper()
            return {"is_valid": is_valid, "critique": content if not is_valid else ""}

        # --- GRAPH CONSTRUCTION ---
        def router(state: PlanState):
            if state["is_valid"] or state["iterations"] >= 3:
                return END
            return "planner"

        workflow = StateGraph(PlanState)
        workflow.add_node("planner", curriculum_agent)
        workflow.add_node("timer", time_agent)
        workflow.add_node("critic", critic_agent)

        workflow.set_entry_point("planner")
        workflow.add_edge("planner", "timer")
        workflow.add_edge("timer", "critic")
        workflow.add_conditional_edges("critic", router)

        app = workflow.compile()

        # --- EXECUTION ---
        inputs = {
            "goal": user_goal,
            "plan": "",
            "critique": "",
            "is_valid": False,
            "iterations": 0
        }

        with st.status("Agents are collaborating...", expanded=True) as status:
            # We stream the graph execution to show progress
            final_state = inputs
            for output in app.stream(inputs):
                for node_name, state_update in output.items():
                    st.write(f"🔄 Node **{node_name}** finished processing...")
                    final_state.update(state_update) # Manually track final state during stream
            
            status.update(label="Study Plan Complete!", state="complete", expanded=False)

        # ==========================================
        # 5. Display Results
        # ==========================================
        if final_state["is_valid"]:
            st.success("✅ Validation Passed! The Critic Agent approved this schedule.")
        else:
            st.warning("⚠️ Max iterations reached. Please review the notes below.")
            with st.expander("See Critic Feedback"):
                st.write(final_state["critique"])
            
        st.markdown("---")
        st.markdown("### 📋 Final Study Plan")
        st.markdown(final_state["plan"])
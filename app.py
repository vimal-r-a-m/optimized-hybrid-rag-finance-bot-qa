import streamlit as st
from src.rag import rag_pipeline
import src.monitor_sqlite as monitor

# 1. Page Config must be the first command
st.set_page_config(page_title='Financial AI Assistant', layout='centered')

st.title("AI Financial Analyst")
st.markdown("---")

# 2. Initialize Chat History
if 'messages' not in st.session_state:
    st.session_state.messages = []

# 3. Display History (This runs on every rerun)
# Using a container helps Streamlit manage the DOM elements better to reduce "ghosting"
chat_container = st.container()
with chat_container:
    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            st.markdown(message['content'])

# 4. User Input Handling
if prompt := st.chat_input("Ask a question about the financial reports..."):
    
    # Reset feedback for next question
    st.session_state.feedback_given = False
    # A. Display user message immediately in the chat container
    with chat_container:
        with st.chat_message("user"):
            st.markdown(prompt)
    
    # B. Add user message to state
    st.session_state.messages.append({"role": "user", "content": prompt})

    # C. Generate Response
    with chat_container:
        with st.chat_message("assistant"):
            with st.spinner("Analyzing documents..."):
                # Run the RAG pipeline
                response_text, sources = rag_pipeline(prompt, k=10)
                
                # Format the final answer
                source_display = "\n\n**Sources:**"
                for s in sources:
                    source_display += f"\n- *{s['id']}* (Confidence: {s['score']:.2f})"
                
                full_response = response_text + source_display
                
                # Display response
                st.markdown(full_response)
    
    # D. Add assistant message to state
    st.session_state.messages.append({"role": "assistant", "content": full_response})

    # Logging the Query to SQLite
    log_id = monitor.log_interaction(prompt, response_text, sources)

    # Storing the log_id in session
    st.session_state['current_log_id'] = log_id
    
    # E. Force a Rerun (Crucial Step)
    # This clears the temporary "input" state and re-renders the clean history from session_state
    st.rerun()
# --- Feedback Buttons ---
if 'current_log_id' in st.session_state:
    st.write('---')
    st.write("Was this answer helpful?")
    col1, col2 = st.columns([1,1])

    if 'feedback_given' not in st.session_state:
        st.session_state.feedback_given = False

    with col1:
        if st.button("Good answer 👍", disabled=st.session_state['feedback_given']):
            monitor.update_feedback(st.session_state['current_log_id'], 1)
            st.success("Thanks for the feedback!")
            st.session_state.feedback_given = True  # Disable further clicks

    with col2:
        if st.button("Bad answer 👎", disabled=st.session_state['feedback_given']):
            monitor.update_feedback(st.session_state['current_log_id'], -1)
            st.error("Thanks, We have logged this issue for the review")
            st.session_state.feedback_given = True  # Disable further clicks
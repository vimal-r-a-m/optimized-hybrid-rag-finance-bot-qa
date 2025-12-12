import streamlit as st
from src.rag import rag_pipeline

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
    
    # E. Force a Rerun (Crucial Step)
    # This clears the temporary "input" state and re-renders the clean history from session_state
    st.rerun()
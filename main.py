from typing import Any,Dict,List
import streamlit as st

from backend.core import run_llm

def _format_sources(context_docs: List[Any]) -> List[str]:
    return [
        str(doc.metadata.get("source") or "Unknown")
        for doc in context_docs
    ]


st.set_page_config(
    page_title="LangChain Documentation Helper",
    layout="centered"
)

st.title("LangChain Documentation Helper")

with st.sidebar:
    st.subheader("Session")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask me anything about LangChain docs. I'll retrieve relevant context and cite sources.",
            "sources": []
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["sources"]:
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- {s}")

prompt = st.chat_input("Ask a question about LangChain")

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "sources": []
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        try:
            with st.spinner("Retrieving docs and generating answer..."):

                result = run_llm(prompt)

                answer = result.get("answer", "")
                sources = _format_sources(result.get("context", []))

            st.markdown(answer)

            if sources:
                with st.expander("Sources"):
                    for source in set(sources):
                        st.markdown(f"- {source}")

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as e:
            st.error("Failed to generate response")
            st.exception(e)
def main():
    print("Hello from documentation-helper!")


if __name__ == "__main__":
    main()

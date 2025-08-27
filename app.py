import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain.agents import initialize_agent, AgentType
from langchain.callbacks import StreamlitCallbackHandler

## Initialize Arxiv and Wikipedia tools
arxiv_wrapper = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
arxiv = ArxivQueryRun(api_wrapper=arxiv_wrapper)

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
wiki = WikipediaQueryRun(api_wrapper=api_wrapper)

## Creating a DuckDuckGo search tool for general purpose search
search = DuckDuckGoSearchRun(name="Search")

## Streamlit UI Setup
st.title("🔎 Search Engine (Gen AI app) using Tools and Agents")

## Sidebar for settings
st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Please enter your Groq API key:", type="password")

## Session state for chat message
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hi, I am a chatbot who can search the web. How can I help you?"
        }
    ]

## Display past messages
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

## Chat input
if prompt := st.chat_input(placeholder="What is machine learning?"):

    ## Append user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    ## ✅ Check if API key is provided
    if not api_key:
        st.error("⚠️ Please enter your Groq API key in the sidebar to continue.")
    else:
        ## Initialize ChatGroq with API key
        llm = ChatGroq(groq_api_key=api_key, model_name="Llama3-8b-8192")

        tools = [search, arxiv, wiki]

        ## Create an agent
        search_agent = initialize_agent(
            tools,
            llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            handle_parsing_errors=True
        )

        ## Get and display response
        with st.chat_message("assistant"):
            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            response = search_agent.run(st.session_state.messages, callbacks=[st_cb])

            st.session_state.messages.append({
                'role': 'assistant',
                'content': response
            })

            st.write(response)


from typing import Any, Dict, List

import streamlit as st

# Import our RAG backend function.
# The frontend does not need to know how retrieval, embeddings,
# Pinecone, tool calling or LLM generation work internally.
#
# run_llm() takes a question and returns:
# {
#     "answer": "Generated answer...",
#     "context": [Document(...), Document(...)]
# }
#
# This is called separation of concerns:
# Frontend handles the UI, backend handles the AI logic.
from backend.core import run_llm


# ============================================================
# 1. HELPER FUNCTION - EXTRACT SOURCES FROM RETRIEVED DOCUMENTS
# ============================================================

# The leading underscore indicates that this function is
# intended for internal use within this Python module.
# It does not actually make the function private.

def _format_sources(context_docs: List[Any]) -> List[str]:

    # context_docs contains the original Document objects
    # returned as artifacts by our retrieval tool in backend/core.py.
    #
    # Each Document contains page_content and metadata.
    # We only need the source URL from its metadata for the UI.

    return [
        str((meta.get("source") or "Unknown"))

        # If context_docs is None or empty, iterate over an
        # empty list instead, avoiding an iteration error.
        for doc in (context_docs or [])

        # getattr(object, attribute_name, default_value)
        # retrieves an attribute without raising AttributeError
        # if that attribute does not exist.
        #
        # getattr(doc, "metadata", None) retrieves doc.metadata.
        # If metadata is missing, it returns None.
        #
        # "or {}" replaces missing or empty metadata
        # with an empty dictionary.
        #
        # The walrus operator (:=) assigns the result to meta
        # and also returns that value within the expression.
        #
        # meta.get("source") retrieves the source URL.
        # If it is missing or empty, we use "Unknown".
        #
        # str() ensures that the final source is a string.
        #
        # NOTE: The "is not None" condition is redundant here
        # because "or {}" already prevents meta from being None.

        if (meta := (getattr(doc, "metadata", None) or {})) is not None
    ]


# A more readable equivalent of the above list comprehension:
#
# def _format_sources(context_docs):
#     sources = []
#
#     for doc in (context_docs or []):
#         meta = getattr(doc, "metadata", None) or {}
#         source = meta.get("source") or "Unknown"
#         sources.append(str(source))
#
#     return sources


# Example input:
#
# [
#     Document(
#         page_content="Deep Agents provide...",
#         metadata={"source": "docs.com/overview"}
#     ),
#     Document(
#         page_content="Subagents allow...",
#         metadata={"source": "docs.com/subagents"}
#     )
# ]
#
#              |
#              v
#       _format_sources()
#              |
#              v
#
# Example output:
#
# [
#     "docs.com/overview",
#     "docs.com/subagents"
# ]
#
# IMPORTANT:
# These are all retrieved sources, not necessarily the exact
# sources that the LLM actually used or cited in its answer.
# Duplicate source URLs are also possible.


# ============================================================
# 2. CONFIGURE THE STREAMLIT PAGE
# ============================================================

# Streamlit's execution model:
#
# Unlike a normal Python script that runs once and terminates,
# Streamlit reruns this script from top to bottom when a user
# submits a chat message or interacts with most widgets.
#
# Ordinary variables are recreated during each execution.
# To preserve information across reruns, we use session_state.

# Configure the browser tab title and page layout.
# page_title controls the browser tab name.
# layout="centered" keeps the main content centered.
st.set_page_config(
    page_title="LangChain Documentation Helper",
    layout="centered"
)

# Display the heading inside the actual application.
st.title("LangChain Documentation Helper")


# ============================================================
# 3. SIDEBAR AND CLEAR CHAT FUNCTIONALITY
# ============================================================

# "with" is Python's context manager syntax.
#
# In Streamlit, it determines which UI container receives
# the elements created inside the block.
#
# Everything inside "with st.sidebar" appears in the sidebar,
# rather than in the main application area.

with st.sidebar:

    st.subheader("Session")

    # st.button() returns True during the execution triggered
    # by clicking this button, and False otherwise.
    #
    # use_container_width=True makes the button occupy
    # the available width of the sidebar.
    if st.button("Clear chat", use_container_width=True):

        # session_state behaves like a dictionary that persists
        # across script reruns within the current user session.
        #
        # pop("messages", None) removes the entire messages key.
        #
        # The second argument, None, is the default returned
        # if the key does not exist, preventing a KeyError.
        #
        # This only clears the frontend conversation history.
        # It does NOT delete documents or embeddings from Pinecone.
        # It also does not affect other users' session states.
        st.session_state.pop("messages", None)

        # Stop the current script execution and trigger a rerun.
        #
        # During the next execution, "messages" will not exist,
        # so the initialization block below recreates the greeting.
        st.rerun()


# ============================================================
# 4. INITIALIZE SESSION STATE (CHAT HISTORY)
# ============================================================

# st.session_state stores information across Streamlit reruns.
#
# Think of it as a dictionary maintained separately
# for each browser session.
#
# These two access methods are equivalent:
#
# st.session_state["messages"]
# st.session_state.messages
#
# We check whether the messages key already exists because
# we only want to initialize it once per session.
#
# Without this if condition, every rerun would overwrite
# the existing conversation with the initial greeting.

if "messages" not in st.session_state:

    # Our chat history is a list of dictionaries.
    #
    # Each dictionary represents a single chat message.
    #
    # role    -> identifies the user or assistant
    # content -> actual text displayed in the chat
    # sources -> list of retrieved source URLs
    #
    # The assistant greeting becomes the first message
    # in every newly initialized conversation.
    #
    # Its sources list is empty because the greeting is
    # hardcoded, not generated through document retrieval.

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask me anything about LangChain docs. I’ll retrieve relevant context and cite sources.",
            "sources": [],
        }
    ]


# Example of how session_state.messages might look
# after one complete question-answer interaction:
#
# [
#     {
#         "role": "assistant",
#         "content": "Ask me anything about LangChain docs.",
#         "sources": []
#     },
#     {
#         "role": "user",
#         "content": "What are Deep Agents?",
#         "sources": []
#     },
#     {
#         "role": "assistant",
#         "content": "Deep Agents are designed for complex tasks...",
#         "sources": ["docs.com/overview", "docs.com/subagents"]
#     }
# ]


# ============================================================
# 5. RENDER ALL PREVIOUS CHAT MESSAGES
# ============================================================

# Since Streamlit reruns the script, we need to reconstruct
# the chat interface using our saved conversation history.
#
# This loop only DISPLAYS existing messages.
# It does not call run_llm() or regenerate old answers.
#
# Therefore, rerendering previous messages does not cause
# additional LLM API calls or retrieval costs.

for msg in st.session_state.messages:

    # st.chat_message() creates a chat container.
    #
    # Passing "user" or "assistant" determines the default
    # avatar and identity of the chat message.
    #
    # The "with" block ensures that everything inside it
    # belongs to this particular chat message container.
    with st.chat_message(msg["role"]):

        # st.markdown() renders the message content.
        #
        # Unlike plain text display, Markdown supports:
        # headings, bold text, lists, links, code blocks, etc.
        #
        # This is useful because LLMs frequently generate
        # answers containing Markdown formatting.
        st.markdown(msg["content"])

        # dict.get() returns None by default if the key is absent.
        #
        # An empty list and None are both falsy in Python.
        #
        # Therefore, the expander is only created when this
        # message actually contains one or more sources.
        if msg.get("sources"):

            # An expander is a collapsible UI container.
            # Users can expand it to inspect retrieved sources.
            #
            # This keeps the chat interface clean instead of
            # displaying every source URL directly below the answer.
            with st.expander("Sources"):

                # Iterate through the list of source URLs.
                for s in msg["sources"]:

                    # "- " is Markdown syntax for a bullet point.
                    st.markdown(f"- {s}")


# IMPORTANT DISTINCTION:
#
# session_state.messages -> stores the conversation DATA
# for loop               -> renders that DATA into the UI
#
# Storing a message does not automatically display it.
# Displaying a message does not automatically store it.


# ============================================================
# 6. ACCEPT A NEW QUESTION FROM THE USER
# ============================================================

# st.chat_input() creates the chat input widget.
#
# The text provided here is the placeholder shown to the user.
#
# When no new question has been submitted, prompt is None.
#
# When the user enters a question and presses Enter,
# Streamlit reruns the script and chat_input returns
# the newly submitted text.

prompt = st.chat_input("Ask a question about LangChain…")


# Only execute the following block if a new, non-empty
# question has been submitted.
#
# This prevents run_llm() from executing when:
# - The user initially opens the application.
# - The application reruns without a new chat submission.
# - The user clears the conversation.

if prompt:

    # --------------------------------------------------------
    # 6A. SAVE THE USER'S MESSAGE
    # --------------------------------------------------------

    # Append the new user message to our conversation history.
    #
    # append() adds a single dictionary to the existing list.
    #
    # The sources list is empty because the user asked
    # a question rather than generating a retrieved answer.
    #
    # Saving the message ensures that it will still be
    # available during the next Streamlit rerun.

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
            "sources": []
        }
    )


    # --------------------------------------------------------
    # 6B. DISPLAY THE USER'S MESSAGE IMMEDIATELY
    # --------------------------------------------------------

    # Why do we display the new message here when we already
    # have a for loop that renders all messages?
    #
    # Because the earlier for loop has already finished
    # executing during this script run.
    #
    # The user message was appended AFTER that loop.
    #
    # Therefore:
    # append()       -> saves it for future reruns
    # chat_message() -> displays it in the current execution

    with st.chat_message("user"):
        st.markdown(prompt)


    # ========================================================
    # 7. GENERATE THE ASSISTANT'S RESPONSE
    # ========================================================

    # Create a separate chat container for the assistant.
    # The spinner, generated answer, sources and any errors
    # will be displayed inside this container.

    with st.chat_message("assistant"):

        # try-except allows us to handle errors gracefully
        # instead of letting an exception interrupt the app.
        try:

            # ------------------------------------------------
            # 7A. DISPLAY LOADING INDICATOR
            # ------------------------------------------------

            # The spinner remains visible while the code inside
            # this block is executing, once it is displayed.
            #
            # It disappears when the context manager exits.
            #
            # IMPORTANT:
            # A spinner does NOT make the backend asynchronous.
            # It is simply a visual loading indicator.
            #
            # run_llm() remains a synchronous, blocking call.
            # This execution waits until the backend returns.
            #
            # It also does not stream tokens to the frontend.

            with st.spinner("Retrieving docs and generating answer…"):


                # --------------------------------------------
                # 7B. CALL OUR AGENTIC RAG BACKEND
                # --------------------------------------------

                # This is the connection between the
                # frontend and backend of our application.
                #
                # Internally, run_llm() executes the LangChain
                # agent we created in backend/core.py.
                #
                # Typical execution:
                #
                # 1. Send the user question to the LLM.
                # 2. LLM decides to call retrieve_context.
                # 3. Generate an embedding for the search query.
                # 4. Perform similarity search in Pinecone.
                # 5. Return retrieved document content to the LLM.
                # 6. LLM generates an answer or retrieves again.
                # 7. Backend extracts the answer and artifacts.
                # 8. Return both to the frontend.
                #
                # Dict[str, Any] is a type annotation.
                # It means the dictionary has string keys and
                # values that may have different data types.
                #
                # This does NOT enforce the return type at runtime.
                #
                # There is no FastAPI endpoint involved here.
                # This is a direct Python function call taking
                # place inside the Streamlit server.

                result: Dict[str, Any] = run_llm(prompt)

                # Example result:
                #
                # {
                #     "answer": "Deep Agents support planning...",
                #     "context": [
                #         Document(...),
                #         Document(...),
                #         Document(...)
                #     ]
                # }


                # IMPORTANT - CONVERSATIONAL MEMORY:
                #
                # We are only passing the latest prompt.
                #
                # Although Streamlit stores the complete chat
                # history, that history is not sent to run_llm().
                #
                # Therefore, the LLM does not automatically
                # remember previous questions and answers.
                #
                # Frontend chat history != LLM conversation memory.


                # --------------------------------------------
                # 7C. EXTRACT AND CLEAN THE ANSWER
                # --------------------------------------------

                # result.get("answer", "") retrieves the answer.
                # If the key does not exist, return an empty string.
                #
                # str() converts the returned value to a string.
                #
                # strip() removes leading and trailing whitespace,
                # including unnecessary spaces and newlines.
                #
                # If the final string is empty, the "or" operator
                # provides a fallback message.
                #
                # Example:
                #
                # "  Hello!  ".strip() -> "Hello!"
                # "".strip()           -> ""
                # "" or "No answer"    -> "No answer"
                #
                # NOTE:
                # If the backend returns None, str(None) becomes
                # "None", which is a non-empty string.
                # The fallback will not execute in that case.

                answer = str(result.get("answer", "")).strip() or "(No answer returned.)"


                # --------------------------------------------
                # 7D. EXTRACT SOURCE URLS FROM CONTEXT
                # --------------------------------------------

                # result.get("context", []) retrieves the list
                # of original Document objects from the backend.
                #
                # If the context key is missing, it returns [].
                #
                # These documents are the artifacts returned
                # by our retrieve_context tool using:
                #
                # @tool(response_format="content_and_artifact")
                #
                # Remember:
                #
                # Content  -> serialized text sent to the LLM
                # Artifact -> original Document objects retained
                #             for downstream application logic
                #
                # Here we are using those artifacts to extract
                # the source URLs and display them in the UI.
                #
                # The frontend does not need to parse the LLM's
                # generated answer to discover retrieved sources.

                sources = _format_sources(
                    result.get("context", [])
                )


            # ------------------------------------------------
            # 7E. DISPLAY THE GENERATED ANSWER
            # ------------------------------------------------

            # We are now outside the spinner context manager,
            # so the loading indicator is removed.
            #
            # The assistant's complete generated answer
            # is rendered using Markdown.
            #
            # This is NOT token streaming. The complete answer
            # is displayed after run_llm() has finished.

            st.markdown(answer)


            # ------------------------------------------------
            # 7F. DISPLAY RETRIEVED SOURCES
            # ------------------------------------------------

            # Only display the sources dropdown when the
            # sources list contains at least one element.

            if sources:

                with st.expander("Sources"):

                    for s in sources:
                        st.markdown(f"- {s}")


            # ------------------------------------------------
            # 7G. SAVE THE ASSISTANT'S RESPONSE
            # ------------------------------------------------

            # Store the generated answer and retrieved sources
            # in the persistent session state.
            #
            # Without this append operation, the assistant's
            # answer would be displayed during this execution
            # but would disappear during the next rerun.
            #
            # By storing the answer and its sources together,
            # we can reconstruct the complete assistant message
            # without querying Pinecone or the LLM again.

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                }
            )

            # One complete question-answer interaction
            # has now been successfully processed.
            #
            # On the next user interaction, the script reruns
            # and the earlier rendering loop displays this
            # newly saved conversation as chat history.


        # ====================================================
        # 8. EXCEPTION HANDLING
        # ====================================================

        # Exception is the base class for most ordinary
        # Python runtime errors.
        #
        # "as e" assigns the exception object to the variable e,
        # allowing us to inspect the actual error.
        #
        # Possible exceptions include:
        #
        # - Invalid or missing API credentials
        # - OpenAI rate limit errors
        # - Network failures and timeouts
        # - Pinecone retrieval errors
        # - Agent recursion limit errors
        # - Unexpected backend response formats

        except Exception as e:

            # Display a user-friendly error message.
            st.error("Failed to generate a response.")

            # Display the actual exception and debugging details.
            #
            # This is useful during development when we need
            # to understand why the backend failed.
            #
            # In production, detailed errors should generally
            # be logged on the server rather than displayed
            # to users, because they may expose internal details.
            st.exception(e)

            # NOTE:
            # The user's question has already been appended
            # to session_state before the backend was called.
            #
            # However, the assistant's error is not saved
            # to session_state in this implementation.
            #
            # Therefore, after another rerun, the unanswered
            # user message remains, but the error display
            # is not reconstructed.

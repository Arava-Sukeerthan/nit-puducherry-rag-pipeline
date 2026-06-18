from langchain_community.llms import Ollama

summary_llm = Ollama(
    model="llama3:8b",
    temperature=0
)

def summarize_conversation(history):

    if len(history) == 0:
        return ""

    conversation_text = ""

    for item in history:

        conversation_text += f"""
User: {item['query']}
Assistant: {item['answer']}
"""

    prompt = f"""
You are a medical memory summarization agent.

Summarize the important facts from this conversation.

Focus on:

1. Diseases discussed
2. Treatments discussed
3. Risk factors discussed
4. Clinical recommendations
5. Follow-up topics

Keep the summary under 150 words.

Conversation:

{conversation_text}

Return ONLY the summary.
"""

    try:

        summary = summary_llm.invoke(
            prompt
        )

        return str(summary).strip()

    except Exception as e:

        print(
            f"Summary Error: {e}"
        )

        return ""
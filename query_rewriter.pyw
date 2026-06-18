import re
from langchain_community.llms import Ollama
from memory.session_memory import get_recent_history

rewriter_llm = Ollama(
    model="llama3:8b",
    temperature=0
)

def rewrite_query(query):

    history = get_recent_history(3)
    print("\n========== SESSION HISTORY ==========")

    # FIXED: Indented the loop and print statement inside the function
    for h in history:
        print("USER:", h["query"])

    print("=====================================")

    # 1. If there's no history, we can't resolve references anyway
    if len(history) == 0:
        return query

    # 2. Check if the query actually contains reference words
    patterns = [
        r"\bit\b",
        r"\bits\b",
        r"\bthis\b",
        r"\bthat\b",
        r"\bthey\b",
        r"\btheir\b",
        r"\bthese\b"
    ]

    needs_rewrite = any(
        re.search(pattern, query.lower()) for pattern in patterns
    )

    if not needs_rewrite:
        print("\nNo coreference detected. Skipping rewrite.")
        return query
        
    # 3. If we have history AND reference words, build the conversation string
    conversation = ""

    for item in history:
        conversation += f"""
User: {item['query']}
Assistant: {item['answer']}
"""

    # FIXED: Indented the prompt variable inside the function
    prompt = f"""
You are an expert medical coreference resolution agent.

Your job is to rewrite the user's query by resolving references using the MOST RECENT medical entity discussed in the conversation.

Conversation History:

{conversation}

Current User Query:

{query}

RULES:

1. Use ONLY the most recently discussed disease, condition, treatment, or medical entity.

2. Resolve references such as:
   - it
   - this
   - that
   - they
   - these
   - the disease
   - the cancer
   - the treatment
   - its
   - their

3. NEVER use older entities if a newer medical entity exists.

4. If no reference exists, return the original query unchanged.

Examples:

Conversation:
User: What is oral cancer?

Current Query:
How is it treated?

Output:
How is oral cancer treated?

----------------------------------

Conversation:
User: What is oral cancer?
User: What is lung cancer?

Current Query:
How is it treated?

Output:
How is lung cancer treated?

----------------------------------

Conversation:
User: What is melanoma?

Current Query:
What are its symptoms?

Output:
What are the symptoms of melanoma?

----------------------------------

Return ONLY the rewritten query.

DO NOT explain.
DO NOT add notes.
DO NOT add quotation marks.
DO NOT add extra text.
"""

    rewritten = rewriter_llm.invoke(prompt)

    # FIXED: Indented the print statements inside the function
    print("\n========== QUERY REWRITER ==========")
    print("Original :", query)
    print("Rewritten:", rewritten)
    print("====================================")

    return str(rewritten).strip()
import os
from dotenv import load_dotenv
from supabase import create_client, Client
from google import genai
from google.genai import types

# --- 1. CONFIGURATION ---
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY") 
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

# --- 2. THE RETRIEVAL FUNCTION ---
def get_nscc_context(user_query):
    """Translates the user's question into math and searches the database."""
    
    # Step 1: Embed the user's question (Notice task_type is now RETRIEVAL_QUERY)
    embed_response = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=user_query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY", 
            output_dimensionality=768
        )
    )
    query_vector = embed_response.embeddings[0].values

    # Step 2: Search Supabase using our custom SQL function
    # A threshold of 0.4 means it's forgiving but won't pull completely random stuff
    search_response = supabase.rpc(
        'match_nscc_docs',
        {
            'query_embedding': query_vector,
            'match_threshold': 0.4, 
            'match_count': 3
        }
    ).execute()

    # Step 3: Format the results into a single text block
    context_text = ""
    if search_response.data:
        for match in search_response.data:
            context_text += f"- {match['content']}\n"
    
    return context_text

# --- 3. THE CHATBOT ENGINE ---
def chat():
    print("🌿 NSCC Wellness Companion Test Environment 🌿")
    print("Type 'quit' to exit.\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ['quit', 'exit']:
            break
            
        print("Companion is thinking...")
        
        # 1. Get the official context from the database
        context = get_nscc_context(user_input)
        
        # 2. Construct the strict System Prompt
        system_instruction = f"""
        You are a caring, empathetic Wellness Companion for NSCC (Nova Scotia Community College) students.
        You are a supportive guide, NOT a therapist or medical professional. Do not diagnose.
        Keep your answers concise, warm, and conversational (1-3 sentences if possible).
        
        CRITICAL RULE: You must use the following official NSCC/Nova Scotia resources to answer the user. 
        If the resources contain a link or phone number relevant to the user's problem, gently provide it.
        If the user mentions words like suicide, hurt, danger, or crisis, immediately provide the 911 and crisis line info.
        
        OFFICIAL NSCC RESOURCES FOUND FOR THIS CONTEXT:
        {context}
        """
        
        # 3. Ask Gemini 2.5 Flash to generate the response
        chat_response = gemini_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=user_input,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.4, # Lower temperature keeps it focused on the facts rather than being overly creative
            )
        )
        
        print(f"\nCompanion: {chat_response.text}\n")
        print("-" * 50)

if __name__ == "__main__":
    chat()
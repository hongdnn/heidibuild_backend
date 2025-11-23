"""
Script to generate embeddings for all medical documents in the database
Run this once to populate embeddings for existing documents
"""
import os
import google.generativeai as genai
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_ANON_KEY = os.environ.get("SUPABASE_ANON_KEY")

print(SUPABASE_ANON_KEY)

# Initialize clients
supabase = create_client(
    SUPABASE_URL,
    SUPABASE_ANON_KEY
)

genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

def get_embedding(text: str):
    """Generate embedding using Gemini"""
    result = genai.embed_content(
        model="models/text-embedding-004",
        content=text,
        task_type="retrieval_document"
    )
    return result['embedding']

def main():
    print("Fetching documents without embeddings...")
    response = supabase.table("medical_documents").select("*").is_("embedding", "null").execute()
    documents = response.data
    
    print(f"Found {len(documents)} documents to process")
    
    for i, doc in enumerate(documents, 1):
        print(f"Processing {i}/{len(documents)}: {doc['title']}")
        
        # Generate embedding
        embedding = get_embedding(doc['description'])
        
        # Update document
        supabase.table("medical_documents").update({
            "embedding": embedding
        }).eq("id", doc['id']).execute()
        
        print(f"✓ Updated {doc['title']}")
    
    print(f"\n✓ Successfully generated embeddings for {len(documents)} documents!")

if __name__ == "__main__":
    main()

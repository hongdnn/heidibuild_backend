from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from typing import List
import google.generativeai as genai
from supabase import create_client, Client
import numpy as np
from dotenv import load_dotenv
import logging


# Add this near the top of your file, after imports
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
load_dotenv()

app = FastAPI(title="Medical Document RAG API")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Supabase client
supabase: Client = create_client(
    os.environ.get("SUPABASE_URL"),
    os.environ.get("SUPABASE_ANON_KEY")
)

# Initialize Gemini
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

class SearchRequest(BaseModel):
    query: str
    
class ConversationAnalysis(BaseModel):
    summary: str
    keywords: List[str]
    emergency_level: str  # "high", "medium", "low"
    primary_concerns: List[str]

class DocumentResponse(BaseModel):
    doc_link: str
    title: str
    description: str
    similarity_score: float

def get_embedding(text: str, task_type: str = "retrieval_document") -> List[float]:
    """Generate embedding using Gemini"""
    try:
        result = genai.embed_content(
            model="models/text-embedding-004",
            content=text,
            task_type=task_type
        )
        return result['embedding']
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")

def calculate_cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Calculate cosine similarity between two vectors"""
    vec1_np = np.array(vec1)
    vec2_np = np.array(vec2)
    
    dot_product = np.dot(vec1_np, vec2_np)
    norm1 = np.linalg.norm(vec1_np)
    norm2 = np.linalg.norm(vec2_np)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return float(dot_product / (norm1 * norm2))

def analyze_conversation_with_gemini(conversation: str) -> dict:
    """
    Use Gemini to analyze patient-clinician conversation and extract key medical information
    """
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        prompt = f"""Analyze this patient-clinician conversation and provide a concise medical summary.

Conversation:
{conversation}

Extract and summarize the following in a brief, clinical format (2-4 sentences max):
1. Primary symptoms and chief complaints
2. Key medical history or vital signs if mentioned
3. Timeline of symptoms
4. Urgency/emergency status (if critical symptoms present)

Respond in a clear, clinical summary format. Be concise and focus on the most critical information."""

        response = model.generate_content(prompt)
        analysis_text = response.text.strip()
        
        print("Gemini Analysis Result:", analysis_text, )
        
        # Create a structured summary
        return {
            "summary": analysis_text,
            "original_query": conversation
        }
        
    except Exception as e:
        logger.error(f"Gemini analysis error: {str(e)}")
        # Fallback to original query if analysis fails
        return {
            "summary": conversation,
            "original_query": conversation
        }

@app.get("/")
async def root():
    return {"message": "Medical Document RAG API is running"}

@app.post("/search", response_model=List[DocumentResponse])
async def search_similar_documents(request: SearchRequest):
    """
    Search for top 3 similar documents based on the query using cosine similarity.
    First analyzes the conversation with Gemini to extract key medical information.
    """
    try:
        # Step 1: Analyze conversation with Gemini
        logger.info("Analyzing conversation with Gemini...")
        analysis = analyze_conversation_with_gemini(request.query)
        clinical_summary = analysis["summary"]
        
        logger.info(f"Clinical Summary: {clinical_summary}")
        
        # Step 2: Generate query embedding from the clinical summary
        query_embedding = get_embedding(clinical_summary, task_type="retrieval_query")
        
        logger.info(f"Query embedding length: {len(query_embedding)}")
        
        # Fetch all documents with embeddings from Supabase
        response = supabase.table("medical_documents")\
            .select("doc_link, title, description, embedding")\
            .not_.is_("embedding", "null")\
            .execute()
        
        documents = response.data
        logger.info(f"Fetched {len(documents)} documents from database")
        
        if not documents:
            return []
        
        # Calculate cosine similarity for each document
        results = []
        for doc in documents:
            doc_embedding = doc['embedding']
            
            # Convert embedding to list if it's a string
            if isinstance(doc_embedding, str):
                import json
                doc_embedding = json.loads(doc_embedding)
            
            similarity = calculate_cosine_similarity(query_embedding, doc_embedding)
            
            results.append({
                "doc_link": doc['doc_link'],
                "title": doc['title'],
                "description": doc['description'],
                "similarity_score": similarity
            })
        
        # Sort by similarity score in descending order and get top 3
        results.sort(key=lambda x: x['similarity_score'], reverse=True)
        top_3_results = results[:3]
        
        # Log results
        logger.info(f"Clinical Summary Used: {clinical_summary}")
        for i, doc in enumerate(top_3_results):
            logger.info(f"Result {i+1}: {doc['title']} - Similarity: {doc['similarity_score']:.4f}")
        
        return top_3_results
        
    except Exception as e:
        logger.error(f"Error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.post("/documents/add")
async def add_document(doc_link: str, title: str, description: str):
    """
    Add a new document to the database with embedding
    """
    try:
        embedding = get_embedding(description, task_type="retrieval_document")
        
        response = supabase.table("medical_documents").insert({
            "doc_link": doc_link,
            "title": title,
            "description": description,
            "embedding": embedding
        }).execute()
        
        return {"message": "Document added successfully", "data": response.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to add document: {str(e)}")

@app.post("/documents/generate-embeddings")
async def generate_embeddings():
    """
    Generate embeddings for all documents that don't have them
    """
    try:
        # Fetch documents without embeddings
        response = supabase.table("medical_documents").select("*").is_("embedding", "null").execute()
        documents = response.data
        
        updated_count = 0
        for doc in documents:
            # Generate embedding
            embedding = get_embedding(doc['description'], task_type="retrieval_document")
            
            # Update document with embedding
            supabase.table("medical_documents").update({
                "embedding": embedding
            }).eq("id", doc['id']).execute()
            
            updated_count += 1
        
        return {
            "message": f"Generated embeddings for {updated_count} documents",
            "count": updated_count
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate embeddings: {str(e)}")

@app.get("/documents")
async def get_all_documents():
    """
    Get all documents from the database
    """
    try:
        response = supabase.table("medical_documents").select("*").execute()
        return {"documents": response.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch documents: {str(e)}")
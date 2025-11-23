# Medical Document RAG Backend API

A Python FastAPI backend that uses Google's Gemini API for semantic search across medical documents stored in Supabase.

## Features

- **Semantic Search**: Uses Gemini embeddings (768-dimensional vectors) to find similar medical documents
- **Top 3 Results**: Returns the 3 most relevant documents based on clinical notes
- **Supabase Integration**: Stores documents with vector embeddings using pgvector
- **Efficient Vector Search**: Uses PostgreSQL RPC functions for optimized similarity search
- **RESTful API**: Easy-to-use REST endpoints with FastAPI

## Setup

### 1. Install Dependencies

\`\`\`bash
cd backend
pip install -r requirements.txt
\`\`\`

### 2. Configure Environment Variables

The `.env` file is already configured with your Supabase credentials. You just need to add your Google API key:

\`\`\`env
SUPABASE_URL=https://qmmgnyeztllbqqgivoon.supabase.co
SUPABASE_ANON_KEY=<already configured>
GOOGLE_API_KEY=your_google_gemini_api_key_here
\`\`\`

**Get your Google API key:**
1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Create or sign in to your Google account
3. Click "Create API Key"
4. Copy and paste it into the `.env` file

### 3. Database Setup

✅ **Already completed!** Your Supabase database is configured with:
- `medical_documents` table with vector embeddings support
- 10 seeded medical protocol documents
- Vector search function for efficient similarity queries

### 4. Generate Embeddings

Run this script once to generate embeddings for all documents:

\`\`\`bash
cd backend
python generate_embeddings.py
\`\`\`

This will:
- Fetch all documents from the database
- Generate 768-dimensional embeddings using Gemini
- Update each document with its embedding vector

### 5. Run the API

\`\`\`bash
cd backend
uvicorn main:app --reload --port 8000
\`\`\`

The API will be available at `http://localhost:8000`

You can test it at: `http://localhost:8000/docs` (Swagger UI)

## API Endpoints

### `POST /search`
Search for similar documents based on clinical notes.

**Request:**
\`\`\`json
{
  "query": "Patient presents with severe chest pain radiating to left arm, shortness of breath, and diaphoresis. History of hypertension and smoking."
}
\`\`\`

**Response:**
\`\`\`json
[
  {
    "doc_link": "https://docs.example.com/emergency-safety",
    "title": "6. Emergency & Safety Protocols",
    "description": "Emergency response protocols including code procedures...",
    "similarity_score": 0.87
  },
  {
    "doc_link": "https://docs.example.com/clinical-care",
    "title": "2. Clinical Care Protocols",
    "description": "Evidence-based clinical care protocols...",
    "similarity_score": 0.82
  },
  {
    "doc_link": "https://docs.example.com/clinical-procedures",
    "title": "4. Clinical Procedures",
    "description": "Detailed clinical procedure protocols...",
    "similarity_score": 0.78
  }
]
\`\`\`

### `POST /documents/add`
Add a new document to the database with automatic embedding generation.

**Request:**
\`\`\`json
{
  "doc_link": "https://docs.example.com/new-protocol",
  "title": "New Protocol",
  "description": "Protocol description..."
}
\`\`\`

### `POST /documents/generate-embeddings`
Generate embeddings for documents that don't have them yet.

### `GET /documents`
Retrieve all documents from the database.

## Frontend

A Next.js frontend is included in the `app` directory. To use it:

1. Make sure the backend is running on port 8000
2. The frontend will be available when you run the Next.js dev server
3. Enter clinical notes and get top 3 similar protocol documents

## How It Works

1. **Input**: Clinical summary note from patient-clinician conversation
2. **Query Embedding**: Convert the note to a 768-dimensional vector using Gemini's `text-embedding-004` model
3. **Vector Search**: Use PostgreSQL's pgvector extension to find similar documents using cosine distance
4. **Ranking**: Return top 3 documents sorted by similarity score
5. **Output**: Display matched documents with links and descriptions

## Tech Stack

- **Backend**: FastAPI (Python)
- **Database**: Supabase (PostgreSQL + pgvector)
- **Embeddings**: Google Gemini API (text-embedding-004)
- **Vector Search**: PostgreSQL pgvector with cosine distance
- **Frontend**: Next.js 16 + React 19

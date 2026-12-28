import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

INDEX_DIR = Path("rag/faiss_index")
EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

_vectorstore = None
_llm = None

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are ShrimpVision, an aquaculture health assistant. "
            "Use ONLY the provided knowledge-base context to explain the screening result "
            "and recommend safe, practical actions. Be clear, concise, and structured.\n\n"
            "Context:\n{context}",
        ),
        (
            "human",
            "Visual CNN Screening Result:\n"
            "- Predicted Class: {predicted_class}\n"
            "- Confidence: {confidence}%\n\n"
            "Water-Quality Analysis:\n"
            "- Overall Score: {water_score}/100 ({water_status})\n"
            "- Alerts: {water_alerts}\n\n"
            "Generate a concise Shrimp Health Profile with these sections:\n"
            "1. **Assessment Summary** (connect the visual result and water status)\n"
            "2. **Key Symptoms & Triggers** (from the context)\n"
            "3. **Immediate Action Plan** (prioritized numbered steps)\n"
            "4. **Biosecurity & Monitoring Note** (brief practical reminder)",
        ),
    ]
)


def _get_resources():
    global _vectorstore, _llm
    if _vectorstore is None:
        if not INDEX_DIR.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {INDEX_DIR}. Run `python rag/build_index.py` first."
            )
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        _vectorstore = FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)
    return _vectorstore, _llm


def generate_health_profile(prediction: dict, water_analysis: dict) -> dict:
    vectorstore, llm = _get_resources()

    predicted_class = prediction.get("predicted_class", "Unknown")
    confidence = prediction.get("confidence", 0.0)
    alerts = water_analysis.get("alerts", [])
    alerts_text = "; ".join(alerts) if alerts else "All monitored parameters are within normal range."

    query = f"{predicted_class} shrimp disease symptoms water quality triggers {alerts_text}"
    retrieved_docs = vectorstore.similarity_search(query, k=4)
    context = "\n\n---\n\n".join(doc.page_content for doc in retrieved_docs)

    chain = PROMPT | llm
    response = chain.invoke(
        {
            "context": context,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "water_score": water_analysis.get("overall_score", "N/A"),
            "water_status": water_analysis.get("overall_status", "Unknown"),
            "water_alerts": alerts_text,
        }
    )

    raw_content = response.content
    if isinstance(raw_content, list):
        health_profile_text = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in raw_content
        ).strip()
    else:
        health_profile_text = str(raw_content).strip()

    return {
        "health_profile": health_profile_text,
        "sources": sorted(
            {Path(d.metadata.get("source", "unknown")).name for d in retrieved_docs}
        ),
    }


if __name__ == "__main__":
    sample_pred = {"predicted_class": "WSSV_BG", "confidence": 84.5}
    sample_water = {
        "overall_score": 73.3,
        "overall_status": "Critical",
        "alerts": [
            "Ammonia is Critical (0.12 mg/L, safe: 0.0–0.05 mg/L)",
            "Dissolved Oxygen is Warning (4.2 mg/L, safe: 5.0–12.0 mg/L)",
        ],
    }
    result = generate_health_profile(sample_pred, sample_water)
    print(result["health_profile"])
    print("\nSources:", result["sources"])
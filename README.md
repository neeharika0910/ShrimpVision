# ShrimpVision

AI-powered shrimp disease screening and water-quality analysis assistant built with **TensorFlow (MobileNetV2)**, **OpenCV**, **LangChain + FAISS + Gemini**, **FastAPI**, **MongoDB Atlas**, and **React (Vite)**.

## Features
- **Visual Disease Screening:** Classifies shrimp images into 4 classes (`Black_Gill`, `Healthy`, `WSSV`, `WSSV_BG`) using a fine-tuned MobileNetV2 CNN.
- **Water-Quality Analyzer:** Evaluates 6 pond metrics (pH, salinity, hardness, ammonia, nitrite, dissolved oxygen) and generates status flags (`Normal`, `Warning`, `Critical`) with an overall score out of 100.
- **RAG Health Profile:** Retrieves grounded aquaculture guidance from a local FAISS vector store (`rag/docs/`) and uses Google Gemini (`gemini-2.5-flash`) to generate a structured action plan.
- **History Tracking:** Persists every screening in MongoDB Atlas and displays past records in the dashboard.

## Project Structure
```text
ShrimpVision/
├── backend/
│   ├── database.py         # MongoDB Atlas connection & history helpers
│   ├── main.py             # FastAPI server (/analyze, /history)
│   └── water_analyzer.py   # 6-parameter water-quality scorer
├── frontend/
│   ├── src/
│   │   ├── App.jsx         # Upload form, water inputs, results & history UI
│   │   └── App.css         # Styling & Markdown layout
│   └── package.json
├── ml/
│   ├── models/             # Saved shrimp_cnn.keras & class_names.json
│   ├── predict.py          # Single-image inference helper
│   ├── preprocess.py       # OpenCV RGB resize & MobileNetV2 preprocessing
│   └── train_cnn.py        # Model training script
├── rag/
│   ├── docs/               # Aquaculture reference text/PDF files
│   ├── build_index.py      # Builds local FAISS vector store
│   └── rag_pipeline.py     # Retrieval + Gemini Health Profile generator
├── .env                    # API keys & MongoDB URI (ignored by Git)
├── .gitignore
└── requirements.txt
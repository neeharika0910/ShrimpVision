import { useState, useEffect } from "react";
import axios from "axios";
import ReactMarkdown from "react-markdown";
import {
  Upload,
  Activity,
  History,
  Droplets,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  FileText,
} from "lucide-react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";
const DEFAULT_WATER = {
  ph: "",
  salinity: "",
  hardness: "",
  ammonia: "",
  nitrite: "",
  dissolved_oxygen: "",
};

const WATER_FIELDS = [
  { key: "ph", label: "pH", step: "0.1", hint: "Safe: 7.5–8.5" },
  { key: "salinity", label: "Salinity (ppt)", step: "0.5", hint: "Safe: 10–30" },
  { key: "hardness", label: "Hardness (mg/L)", step: "1", hint: "Safe: 100–300" },
  { key: "ammonia", label: "Ammonia (mg/L)", step: "0.01", hint: "Safe: < 0.05" },
  { key: "nitrite", label: "Nitrite (mg/L)", step: "0.01", hint: "Safe: < 0.1" },
  {
    key: "dissolved_oxygen",
    label: "Dissolved Oxygen (mg/L)",
    step: "0.1",
    hint: "Safe: 5.0–12.0",
  },
];

function StatusBadge({ status }) {
  const cls =
    status === "Normal"
      ? "badge normal"
      : status === "Warning"
        ? "badge warning"
        : "badge critical";
  return <span className={cls}>{status}</span>;
}

export default function App() {
  const [tab, setTab] = useState("analyze");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [water, setWater] = useState(DEFAULT_WATER);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  const handleFileChange = (e) => {
    const selected = e.target.files?.[0];
    if (!selected) return;
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setError("");
  };

  const handleWaterChange = (key, value) => {
    setWater((prev) => ({ ...prev, [key]: value }));
  };

  const loadHistory = async () => {
    setHistoryLoading(true);
    try {
      const res = await axios.get(`${API_BASE}/history?limit=20`);
      setHistory(res.data.items || []);
    } catch (err) {
      setError(err.response?.data?.detail || "Could not load screening history.");
    } finally {
      setHistoryLoading(false);
    }
  };

  useEffect(() => {
    if (tab === "history") loadHistory();
  }, [tab]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) {
      setError("Please upload a shrimp image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("image", file);
      Object.entries(water).forEach(([k, v]) => formData.append(k, v));

      const res = await axios.post(`${API_BASE}/analyze`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setResult(res.data);
    } catch (err) {
      setError(
        err.response?.data?.detail || "Analysis failed. Check backend logs."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>ShrimpVision</h1>
          <p className="subtitle">
            AI Shrimp Disease Screening &amp; Water-Quality Assistant
          </p>
        </div>
        <nav className="tabs">
          <button
            className={tab === "analyze" ? "tab active" : "tab"}
            onClick={() => setTab("analyze")}
          >
            <Activity size={16} /> New Screening
          </button>
          <button
            className={tab === "history" ? "tab active" : "tab"}
            onClick={() => setTab("history")}
          >
            <History size={16} /> History
          </button>
        </nav>
      </header>

      {error && (
        <div className="alert-box">
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      {tab === "analyze" && (
        <main className="grid">
          <form className="card" onSubmit={handleSubmit}>
            <h2>
              <Upload size={18} /> 1. Shrimp Image &amp; Pond Readings
            </h2>

            <label className="dropzone">
              <input
                type="file"
                accept="image/*"
                onChange={handleFileChange}
                hidden
              />
              {preview ? (
                <img src={preview} alt="Shrimp preview" className="preview" />
              ) : (
                <div className="dropzone-placeholder">
                  <Upload size={28} />
                  <span>Click to upload a shrimp photo</span>
                  <small>JPG, PNG, or WEBP</small>
                </div>
              )}
            </label>

            <h3 className="section-title">
              <Droplets size={16} /> Water-Quality Parameters
            </h3>
            <div className="fields">
              {WATER_FIELDS.map(({ key, label, step, hint }) => (
                <label key={key} className="field">
                  <span>{label}</span>
                  <input
                    type="number"
                    step={step}
                    value={water[key]}
                    onChange={(e) => handleWaterChange(key, e.target.value)}
                    required
                  />
                  <small>{hint}</small>
                </label>
              ))}
            </div>

            <button type="submit" className="btn-primary" disabled={loading}>
              {loading ? (
                <>
                  <Loader2 size={18} className="spin" /> Analyzing...
                </>
              ) : (
                "Analyze Shrimp Health"
              )}
            </button>
          </form>

          <section className="card result-panel">
            <h2>
              <FileText size={18} /> 2. Shrimp Health Profile
            </h2>

            {!result && !loading && (
              <div className="empty-state">
                <CheckCircle2 size={36} />
                <p>
                  Upload a shrimp image and submit water readings to generate a
                  screening result and action plan.
                </p>
              </div>
            )}

            {loading && (
              <div className="empty-state">
                <Loader2 size={36} className="spin" />
                <p>Running CNN classifier, water checks, and RAG guidance...</p>
              </div>
            )}

            {result && (
              <div className="results">
                <div className="summary-row">
                  <div className="metric">
                    <span className="metric-label">Visual Prediction</span>
                    <strong className="metric-value">
                      {result.prediction.predicted_class}
                    </strong>
                    <span className="metric-sub">
                      {result.prediction.confidence}% confidence
                    </span>
                  </div>
                  <div className="metric">
                    <span className="metric-label">Water Health Score</span>
                    <strong className="metric-value">
                      {result.water_analysis.overall_score}/100
                    </strong>
                    <StatusBadge status={result.water_analysis.overall_status} />
                  </div>
                </div>

                <h3>Parameter Breakdown</h3>
                <div className="param-list">
                  {result.water_analysis.parameters.map((p) => (
                    <div key={p.parameter} className="param-item">
                      <div>
                        <strong>{p.label}</strong>
                        <small>
                          {p.value} {p.unit} (safe: {p.safe_range})
                        </small>
                      </div>
                      <StatusBadge status={p.status} />
                    </div>
                  ))}
                </div>

                <h3>AI Recommendations</h3>
                <div className="profile-text markdown-body">
                  <ReactMarkdown>{result.health_profile}</ReactMarkdown>
                </div>

                {result.sources?.length > 0 && (
                  <p className="sources">
                    Sources: {result.sources.join(", ")}
                  </p>
                )}
              </div>
            )}
          </section>
        </main>
      )}

      {tab === "history" && (
        <section className="card">
          <div className="history-header">
            <h2>Recent Screenings</h2>
            <button className="btn-secondary" onClick={loadHistory}>
              Refresh
            </button>
          </div>

          {historyLoading ? (
            <p className="muted">Loading history...</p>
          ) : history.length === 0 ? (
            <p className="muted">No screenings saved yet.</p>
          ) : (
            <div className="history-list">
              {history.map((item) => (
                <div key={item.id} className="history-item">
                  <div>
                    <strong>{item.prediction?.predicted_class || "Unknown"}</strong>{" "}
                    <span className="muted">
                      ({item.prediction?.confidence ?? 0}% confidence)
                    </span>
                    <div className="muted small">
                      {item.filename} ·{" "}
                      {new Date(item.created_at).toLocaleString()}
                    </div>
                  </div>
                  <div className="history-right">
                    <span>Water: {item.water_analysis?.overall_score}/100</span>
                    <StatusBadge
                      status={item.water_analysis?.overall_status || "Unknown"}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
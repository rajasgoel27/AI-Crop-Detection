"use client";

import { useCallback, useRef, useState } from "react";
import axios from "axios";

interface PredictionResult {
  predicted_disease: string;
  confidence_score: number;
  preventive_measures: string[];
}

const FASTAPI_URL = process.env.NEXT_PUBLIC_FASTAPI_URL || "http://127.0.0.1:8000";

export default function Page() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const onFileSelect = useCallback((selectedFile: File) => {
    if (!selectedFile.type.startsWith("image/")) {
      setError("Please upload an image file (JPG, PNG, WEBP, BMP). ");
      setFile(null);
      setPreview(null);
      return;
    }

    setError("");
    setResult(null);
    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
  }, []);

  const onInputChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = event.target.files?.[0];
    if (selectedFile) {
      onFileSelect(selectedFile);
    }
  };

  const onDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    const droppedFile = event.dataTransfer.files?.[0];
    if (droppedFile) {
      onFileSelect(droppedFile);
    }
  };

  const onAnalyze = async () => {
    if (!file) {
      setError("Upload an image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await axios.post<PredictionResult>(`${FASTAPI_URL}/predict`, formData, {
        headers: {
          "Content-Type": "multipart/form-data",
        },
        timeout: 30000,
      });

      setResult(response.data);
    } catch (err: unknown) {
      if (axios.isAxiosError(err)) {
        const detail = err.response?.data?.detail;
        setError(typeof detail === "string" ? detail : "Could not process image.");
      } else {
        setError("Unexpected error while contacting FastAPI server.");
      }
    } finally {
      setLoading(false);
    }
  };

  const onReset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError("");
    if (inputRef.current) {
      inputRef.current.value = "";
    }
  };

  return (
    <main className="min-h-screen bg-gradient-to-b from-emerald-50 via-amber-50 to-lime-100 px-4 py-10 text-slate-800">
      <div className="mx-auto max-w-3xl">
        <section className="mb-8 rounded-3xl border border-emerald-200/70 bg-white/70 p-6 shadow-sm backdrop-blur sm:p-8">
          <p className="mb-2 inline-flex rounded-full bg-emerald-100 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-emerald-700">
            PlantVillage + MobileNetV2 Workflow
          </p>
          <h1 className="text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl">
            AI-Based Crop Disease Detection
          </h1>
          <p className="mt-3 text-sm leading-relaxed text-slate-600 sm:text-base">
            Upload a crop leaf image, run the FastAPI prediction endpoint, and get a disease label,
            confidence score, and preventive measures in one scan.
          </p>
        </section>

        <section className="rounded-3xl border border-emerald-200 bg-white p-4 shadow-lg shadow-emerald-100 sm:p-6">
          <div
            className={`rounded-2xl border-2 border-dashed p-8 text-center transition ${
              dragActive
                ? "border-emerald-500 bg-emerald-50"
                : "border-emerald-300 bg-emerald-50/40 hover:bg-emerald-50"
            }`}
            onDragOver={(event) => {
              event.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={onDrop}
            onClick={() => inputRef.current?.click()}
          >
            <p className="text-lg font-semibold text-emerald-900">Upload and Scan</p>
            <p className="mt-2 text-sm text-slate-600">Drag and drop a leaf image or click to browse</p>
            <p className="mt-2 text-xs text-slate-500">Accepted: JPG, PNG, WEBP, BMP</p>
            <input
              ref={inputRef}
              className="hidden"
              type="file"
              accept="image/*"
              onChange={onInputChange}
            />
          </div>

          {preview && (
            <div className="mt-5 overflow-hidden rounded-2xl border border-emerald-100 bg-emerald-50/30">
              <img src={preview} alt="Leaf preview" className="h-64 w-full object-cover" />
            </div>
          )}

          <div className="mt-5 flex flex-col gap-3 sm:flex-row">
            <button
              type="button"
              onClick={onAnalyze}
              disabled={loading || !file}
              className="inline-flex flex-1 items-center justify-center rounded-xl bg-emerald-600 px-4 py-3 text-sm font-semibold text-white transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? "Scanning..." : "Scan Leaf"}
            </button>
            <button
              type="button"
              onClick={onReset}
              className="rounded-xl border border-slate-300 px-4 py-3 text-sm font-medium text-slate-700 transition hover:bg-slate-50"
            >
              Reset
            </button>
          </div>

          {loading && (
            <div className="mt-4 rounded-xl border border-emerald-100 bg-emerald-50 p-3 text-sm text-emerald-800">
              Running preprocessing (224x224 + normalization) and mock MobileNetV2 inference...
            </div>
          )}

          {error && (
            <div className="mt-4 rounded-xl border border-red-200 bg-red-50 p-3 text-sm text-red-700">
              {error}
            </div>
          )}

          {result && (
            <div className="mt-6 space-y-4 rounded-2xl border border-emerald-200 bg-emerald-50/40 p-5">
              <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
                <div>
                  <p className="text-xs font-semibold uppercase tracking-wider text-emerald-700">Prediction</p>
                  <h2 className="text-2xl font-bold text-slate-900">{result.predicted_disease}</h2>
                </div>
                <p className="text-sm font-semibold text-emerald-700">
                  Confidence: {(result.confidence_score * 100).toFixed(2)}%
                </p>
              </div>

              <div className="h-2 w-full overflow-hidden rounded-full bg-emerald-100">
                <div
                  className="h-full rounded-full bg-emerald-500 transition-all duration-700"
                  style={{ width: `${Math.max(0, Math.min(100, result.confidence_score * 100))}%` }}
                />
              </div>

              <div>
                <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-emerald-700">
                  Preventive Measures
                </p>
                <ul className="space-y-2">
                  {result.preventive_measures.map((measure, index) => (
                    <li
                      key={`${measure}-${index}`}
                      className="rounded-lg border border-emerald-100 bg-white px-3 py-2 text-sm text-slate-700"
                    >
                      {measure}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </section>
      </div>
    </main>
  );
}

import { useState } from "react";

export default function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleImage = (e) => {
    const file = e.target.files[0];
    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult(null);
  };

  const analyze = async () => {
    if (!image) return;
    setLoading(true);

    const formData = new FormData();
    formData.append("file", image);

    const res = await fetch("http://localhost:8000/predict", {
      method: "POST",
      body: formData
    });

    const data = await res.json();
    setResult(data);
    setLoading(false);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-green-100 to-green-300 flex items-center justify-center p-6">
      <div className="bg-white rounded-2xl shadow-xl w-full max-w-md p-6">
        <h1 className="text-3xl font-bold text-center text-green-700">
          🍏 Food Quality Detection
        </h1>
        <p className="text-center text-gray-500 mb-4">
          React + AI System
        </p>

        <input
          type="file"
          accept="image/*"
          onChange={handleImage}
          className="w-full mb-4"
        />

        {preview && (
          <img
            src={preview}
            className="rounded-xl shadow mb-4"
          />
        )}

        <button
          onClick={analyze}
          className="w-full bg-green-600 text-white py-3 rounded-xl font-semibold"
        >
          {loading ? "Analyzing..." : "Analyze"}
        </button>

        {result && (
          <div className="mt-4 text-center">
            {result.status !== "FOOD" ? (
              <p className="text-red-600 font-bold text-xl">
                ❌ Invalid Object
              </p>
            ) : (
              <>
                <p className={`text-2xl font-bold ${
                  result.quality === "Fresh"
                    ? "text-green-600"
                    : "text-red-600"
                }`}>
                  {result.quality}
                </p>
                <p className="text-gray-500">
                  Confidence: {(result.confidence * 100).toFixed(1)}%
                </p>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

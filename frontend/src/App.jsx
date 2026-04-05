
import React, { useState } from 'react';
import axios from 'axios';
import UploadPanel from './components/UploadPanel';
import StatsBar    from './components/StatsBar';
import ResultCard  from './components/ResultCard';

const API = 'http://localhost:8000/api';

export default function App() {
  const [loading, setLoading] = useState(false);
  const [result,  setResult]  = useState(null);
  const [error,   setError]   = useState(null);

  const handleSubmit = async (file, params) => {
    setLoading(true);
    setError(null);
    setResult(null);

    const form = new FormData();
    form.append('image', file);
    form.append('method', params.method);
    
    // We send all parameters. The Django backend can pull what it needs
    // depending on the selected method.
    form.append('k', params.k);
    form.append('sigma', params.method === 'sift' ? params.sift_sigma : params.sigma);
    form.append('threshold_ratio', params.threshold_ratio);
    form.append('nms_size', params.nms_size);
    form.append('num_octaves', params.num_octaves);
    form.append('scales_per_octave', params.scales_per_octave);
    form.append('contrast_thresh', params.contrast_thresh);

    try {
      const { data } = await axios.post(`${API}/detect/`, form, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setResult(data);
    } catch (err) {
      setError(
        err.response?.data?.error ||
        err.message ||
        'Unknown error occurred.'
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      {/* Header */}
      <header className="app-header">
        <h1>Harris, λ- <span>&</span> SIFT Detector</h1>
        <p>Assignment 3 — Feature Extraction from Scratch · Django + React</p>
      </header>

      {/* Upload + controls */}
      <UploadPanel onSubmit={handleSubmit} loading={loading} />

      {/* Error */}
      {error && <div className="error-box">⚠ {error}</div>}

      {/* Loading */}
      {loading && (
        <div className="loader-wrap">
          <div className="spinner" />
          <span>Computing features... this may take a moment for SIFT.</span>
        </div>
      )}

      {/* Stats */}
      {result && !loading && <StatsBar result={result} />}

      {/* Result images */}
      {result && !loading && (
        <div className="results-grid">
          {result.harris_result && (
            <ResultCard
              title="Harris Corner Detection"
              method="harris"
              base64Img={result.harris_result}
              count={result.harris_count}
              time={result.harris_time}
            />
          )}
          {result.lambda_result && (
            <ResultCard
              title="λ- (Min Eigenvalue) Detection"
              method="lambda"
              base64Img={result.lambda_result}
              count={result.lambda_count}
              time={result.lambda_time}
            />
          )}
          {result.sift_result && (
            <ResultCard
              title="Scale-Invariant Feature Transform (SIFT)"
              method="sift"
              base64Img={result.sift_result}
              count={result.sift_count}
              time={result.sift_time}
            />
          )}
        </div>
      )}
    </div>
  );
}

import React, { useState, useRef } from 'react';

const DEFAULT_PARAMS = {
  method: 'both',
  // Harris / Lambda parameters
  k: 0.05,
  sigma: 1.0,
  threshold_ratio: 0.01,
  nms_size: 7,
  // SIFT parameters
  sift_sigma: 1.6,
  num_octaves: 3,
  scales_per_octave: 3,
  contrast_thresh: 0.03,
};

export default function UploadPanel({ onSubmit, loading }) {
  const [file, setFile]         = useState(null);
  const [preview, setPreview]   = useState(null);
  const [drag, setDrag]         = useState(false);
  const [params, setParams]     = useState(DEFAULT_PARAMS);
  const inputRef                = useRef();

  const handleFile = (f) => {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
  };

  const handleParam = (key, val) =>
    setParams(p => ({ ...p, [key]: val }));

  const handleSubmit = () => {
    if (!file) return;
    onSubmit(file, params);
  };

  const isSift = params.method === 'sift';

  return (
    <div className="upload-panel">
      {/* ── Drop zone ── */}
      <div
        className={`drop-zone ${drag ? 'drag-over' : ''}`}
        onDragOver={e => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={e => { e.preventDefault(); setDrag(false); handleFile(e.dataTransfer.files[0]); }}
        onClick={() => inputRef.current.click()}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          style={{ display: 'none' }}
          onChange={e => handleFile(e.target.files[0])}
        />
        <span className="drop-icon">🖼</span>
        {file ? (
          <>
            <span className="filename">{file.name}</span>
            {preview && <img src={preview} alt="preview" className="preview-thumb" />}
          </>
        ) : (
          <p>Drop an image here<br />or click to browse<br /><br />PNG · JPEG · BMP · TIFF</p>
        )}
      </div>

      {/* ── Controls ── */}
      <div className="controls-grid">
        {/* Method */}
        <div className="control-group">
          <label>Detection Method</label>
          <select value={params.method} onChange={e => handleParam('method', e.target.value)}>
            <option value="both">Both (Harris + λ-)</option>
            <option value="harris">Harris Only</option>
            <option value="lambda_minus">λ- (Min Eigenvalue) Only</option>
            <option value="sift">SIFT (Scale-Invariant)</option>
          </select>
        </div>

        {/* ── CONDITIONAL RENDERING: SIFT CONTROLS ── */}
        {isSift ? (
          <>
            <div className="control-group">
              <div className="label-row">
                <label>Base σ (sigma)</label>
                <span className="val-badge">{params.sift_sigma.toFixed(1)}</span>
              </div>
              <input
                type="range" min={0.5} max={3.0} step={0.1}
                value={params.sift_sigma}
                onChange={e => handleParam('sift_sigma', parseFloat(e.target.value))}
              />
            </div>
            
            <div className="control-group">
              <div className="label-row">
                <label>Number of Octaves</label>
                <span className="val-badge">{params.num_octaves}</span>
              </div>
              <input
                type="range" min={1} max={6} step={1}
                value={params.num_octaves}
                onChange={e => handleParam('num_octaves', parseInt(e.target.value))}
              />
            </div>

            <div className="control-group">
              <div className="label-row">
                <label>Scales per Octave</label>
                <span className="val-badge">{params.scales_per_octave}</span>
              </div>
              <input
                type="range" min={1} max={5} step={1}
                value={params.scales_per_octave}
                onChange={e => handleParam('scales_per_octave', parseInt(e.target.value))}
              />
            </div>

            <div className="control-group">
              <div className="label-row">
                <label>Contrast Threshold</label>
                <span className="val-badge">{params.contrast_thresh.toFixed(3)}</span>
              </div>
              <input
                type="range" min={0.01} max={0.10} step={0.01}
                value={params.contrast_thresh}
                onChange={e => handleParam('contrast_thresh', parseFloat(e.target.value))}
              />
            </div>
          </>
        ) : (
          /* ── CONDITIONAL RENDERING: HARRIS/LAMBDA CONTROLS ── */
          <>
            <div className="control-group">
              <div className="label-row">
                <label>Harris k constant</label>
                <span className="val-badge">{params.k.toFixed(3)}</span>
              </div>
              <input
                type="range" min={0.01} max={0.15} step={0.005}
                value={params.k}
                onChange={e => handleParam('k', parseFloat(e.target.value))}
              />
            </div>

            <div className="control-group">
              <div className="label-row">
                <label>Gaussian σ (sigma)</label>
                <span className="val-badge">{params.sigma.toFixed(1)}</span>
              </div>
              <input
                type="range" min={0.5} max={3.0} step={0.1}
                value={params.sigma}
                onChange={e => handleParam('sigma', parseFloat(e.target.value))}
              />
            </div>

            <div className="control-group">
              <div className="label-row">
                <label>Threshold Ratio</label>
                <span className="val-badge">{params.threshold_ratio.toFixed(3)}</span>
              </div>
              <input
                type="range" min={0.001} max={0.1} step={0.001}
                value={params.threshold_ratio}
                onChange={e => handleParam('threshold_ratio', parseFloat(e.target.value))}
              />
            </div>

            <div className="control-group">
              <div className="label-row">
                <label>NMS Window Size</label>
                <span className="val-badge">{params.nms_size}px</span>
              </div>
              <input
                type="range" min={3} max={21} step={2}
                value={params.nms_size}
                onChange={e => handleParam('nms_size', parseInt(e.target.value))}
              />
            </div>
          </>
        )}

        <button
          className="run-btn"
          onClick={handleSubmit}
          disabled={!file || loading}
        >
          {loading ? 'Processing…' : '▶ Run Detection'}
        </button>
      </div>
    </div>
  );
}
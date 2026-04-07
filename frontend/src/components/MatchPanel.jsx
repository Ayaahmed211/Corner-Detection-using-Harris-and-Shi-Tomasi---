import React, { useState, useRef } from 'react';

const DEFAULT_PARAMS = {
  method: 'both',
};

export default function MatchPanel({ onSubmit, loading }) {
  const [files, setFiles] = useState([]);
  const [previews, setPreviews] = useState([]);
  const [drag, setDrag] = useState(false);
  const [params, setParams] = useState(DEFAULT_PARAMS);
  const [mode, setMode] = useState('multiple'); // 'two' or 'multiple'
  const inputRef = useRef();

  const handleFiles = (fileList) => {
    const newFiles = Array.from(fileList);
    const validFiles = newFiles.filter(f => f.type.startsWith('image/'));

    if (validFiles.length !== newFiles.length) {
      alert('Only image files are allowed');
      return;
    }

    // For two-image mode, limit to exactly 2 images total
    if (mode === 'two' && files.length + validFiles.length > 2) {
      alert('Two-image mode allows only 2 images total. Please remove an image first or switch to multiple images mode.');
      return;
    }

    // Add new files to existing ones
    setFiles(prevFiles => [...prevFiles, ...validFiles]);
    setPreviews(prevPreviews => [...prevPreviews, ...validFiles.map(f => URL.createObjectURL(f))]);

    // Reset input to allow selecting the same file again
    inputRef.current.value = '';
  };

  const handleParam = (key, val) =>
    setParams(p => ({ ...p, [key]: val }));

  const handleSubmit = () => {
    const minFiles = mode === 'two' ? 2 : 2;
    const maxFiles = mode === 'two' ? 2 : Infinity;

    if (files.length < minFiles) {
      alert(`Please select at least ${minFiles} images for matching`);
      return;
    }

    if (files.length > maxFiles) {
      alert(`Please select no more than ${maxFiles} images for matching`);
      return;
    }

    onSubmit(files, params);
  };

  const removeFile = (index) => {
    const newFiles = files.filter((_, i) => i !== index);
    const newPreviews = previews.filter((_, i) => i !== index);
    setFiles(newFiles);
    setPreviews(newPreviews);
  };

  const clearAll = () => {
    setFiles([]);
    setPreviews([]);
  };

  return (
    <div className="match-panel">
      {/* ── Mode Selection ── */}
      <div className="mode-selection">
        <h4>Select Matching Mode:</h4>
        <div className="mode-buttons">
          <button
            className={`mode-btn ${mode === 'two' ? 'active' : ''}`}
            onClick={() => {
              setMode('two');
              clearAll(); // Clear files when switching modes
            }}
          >
            Two Images
          </button>
          <button
            className={`mode-btn ${mode === 'multiple' ? 'active' : ''}`}
            onClick={() => {
              setMode('multiple');
              clearAll(); // Clear files when switching modes
            }}
          >
            Multiple Images
          </button>
        </div>
      </div>

      {/* ── Drop zone ── */}
      <div
        className={`drop-zone ${drag ? 'drag-over' : ''}`}
        onDragOver={e => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={e => { e.preventDefault(); setDrag(false); handleFiles(e.dataTransfer.files); }}
        onClick={() => inputRef.current.click()}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          onChange={e => handleFiles(e.target.files)}
          style={{ display: 'none' }}
        />
        <div className="drop-zone-content">
          <div className="drop-icon">📸</div>
          <p>
            {mode === 'two'
              ? files.length === 0
                ? 'Drop first image here or click to select'
                : files.length === 1
                  ? 'Drop second image here or click to select'
                  : 'Two images selected - ready to match!'
              : 'Drop images here or click to select'
            }
          </p>
          <small>
            {mode === 'two'
              ? files.length < 2
                ? `Select ${2 - files.length} more image${2 - files.length === 1 ? '' : 's'}`
                : 'Ready for matching'
              : 'Add images one by one for feature matching'
            }
          </small>
        </div>
      </div>

      {/* ── File previews ── */}
      {previews.length > 0 && (
        <div className="file-previews">
          <h4>
            Selected Images ({files.length})
            {mode === 'two' && files.length === 2 && (
              <span className="mode-indicator"> — Ready for matching</span>
            )}
            {mode === 'two' && files.length < 2 && (
              <span className="mode-indicator"> — Need {2 - files.length} more</span>
            )}
          </h4>
          <div className={`preview-grid ${mode === 'two' ? 'two-images' : ''}`}>
            {previews.map((preview, index) => (
              <div key={index} className="preview-item">
                <img src={preview} alt={`Preview ${index + 1}`} />
                <div className="preview-overlay">
                  <button
                    className="remove-btn"
                    onClick={() => removeFile(index)}
                    title="Remove image"
                  >
                    ✕
                  </button>
                  <span className="file-name">{files[index].name}</span>
                  {mode === 'two' && (
                    <span className="image-label">
                      Image {index + 1}
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Parameters ── */}
      <div className="params">
        <label>
          <span>Method:</span>
          <select
            value={params.method}
            onChange={e => handleParam('method', e.target.value)}
          >
            <option value="ssd">SSD (Sum of Squared Differences)</option>
            <option value="ncc">NCC (Normalized Cross-Correlation)</option>
            <option value="both">Both SSD and NCC</option>
          </select>
        </label>
      </div>

      {/* ── Submit ── */}
      <button
        className="submit-btn"
        onClick={handleSubmit}
        disabled={loading || (mode === 'two' ? files.length !== 2 : files.length < 2)}
      >
        {loading
          ? 'Matching...'
          : mode === 'two'
            ? 'Match Two Images'
            : 'Match Features'
        }
      </button>
    </div>
  );
}
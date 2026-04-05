import React from 'react';

export default function ResultCard({ title, method, base64Img, count, time }) {
  return (
    <div className="result-card">
      <div className="result-card-header">
        <h3>{title}</h3>
        <span className={`method-badge ${method}`}>
          {method === 'harris' ? 'Harris R' : 'λ- Min Eigenvalue'}
        </span>
      </div>

      <div className="result-card-body">
        <div className="result-image-wrap">
          <img
            src={`data:image/png;base64,${base64Img}`}
            alt={`${title} result`}
          />
          <div className="corner-count-overlay">
            ● {count} corners
          </div>
        </div>

        <div className="result-meta">
          <div className="meta-item">
            <span className="meta-label">Keypoints detected</span>
            <span className="meta-val">{count}</span>
          </div>
          <div className="meta-item">
            <span className="meta-label">Computation time</span>
            <span className="meta-val">{time}s</span>
          </div>
          <div className="meta-item">
            <span className="meta-label">Overlay colour</span>
            <span className="meta-val">{method === 'harris' ? '🔴 Red' : '🟢 Green'}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
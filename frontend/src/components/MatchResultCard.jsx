import React from 'react';

export default function MatchResultCard({ pair }) {
  const { image_a, image_b, method, good_matches, computation_time_ms, result_image_base64 } = pair;

  return (
    <div className="match-result-card">
      <div className="match-result-header">
        <h3>{image_a} ↔ {image_b}</h3>
        <span className={`method-badge ${method}`}>
          {method.toUpperCase()}
        </span>
      </div>

      <div className="match-result-body">
        <div className="match-image-wrap">
          <img
            src={`data:image/jpeg;base64,${result_image_base64}`}
            alt={`Match result for ${image_a} and ${image_b}`}
          />
          <div className="match-count-overlay">
            🔗 {good_matches} matches
          </div>
        </div>

        <div className="match-meta">
          <div className="meta-item">
            <span className="meta-label">Good matches found</span>
            <span className="meta-val">{good_matches}</span>
          </div>
          <div className="meta-item">
            <span className="meta-label">Computation time</span>
            <span className="meta-val">{computation_time_ms.toFixed(2)}ms</span>
          </div>
          <div className="meta-item">
            <span className="meta-label">Matching method</span>
            <span className="meta-val">
              {method === 'ssd' ? 'Sum of Squared Differences' :
               method === 'ncc' ? 'Normalized Cross-Correlation' :
               'Both methods'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
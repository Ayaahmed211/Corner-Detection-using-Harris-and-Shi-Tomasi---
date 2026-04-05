import React from 'react';

export default function StatsBar({ result }) {
  const chips = [];

  if (result.harris_count !== undefined)
    chips.push({ label: 'Harris Corners',    value: result.harris_count,              cls: 'red' });
  if (result.lambda_count !== undefined)
    chips.push({ label: 'λ- Corners',        value: result.lambda_count,              cls: 'green' });
  if (result.harris_time !== undefined)
    chips.push({ label: 'Harris Time',       value: `${result.harris_time}s`,         cls: '' });
  if (result.lambda_time !== undefined)
    chips.push({ label: 'λ- Time',           value: `${result.lambda_time}s`,         cls: '' });
  // Add these to the chips array
  if (result.sift_count !== undefined)
    chips.push({ label: 'SIFT Keypoints', value: result.sift_count, cls: 'blue' });
  if (result.sift_time !== undefined)
    chips.push({ label: 'SIFT Time', value: `${result.sift_time}s`, cls: '' });

  chips.push({ label: 'Total Time', value: `${result.total_time}s`, cls: '' });

  return (
    <div className="stats-bar">
      {chips.map((c, i) => (
        <div key={i} className={`stat-chip ${c.cls}`}>
          <span className="stat-label">{c.label}</span>
          <span className="stat-value">{c.value}</span>
        </div>
      ))}
    </div>
  );
}
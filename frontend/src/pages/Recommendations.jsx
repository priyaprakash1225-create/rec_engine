import { useState, useEffect } from 'react';
import { Star, AlertCircle, Sparkles } from 'lucide-react';
import { fetchUsers, fetchRecommendations, fetchUserHistory } from '../api';

const MODEL_OPTIONS = [
  { key: 'svd', label: 'SVD (From Scratch)', desc: 'R ≈ U × Σ × V^T' },
  { key: 'hybrid', label: 'Hybrid (SVD + NLP)', desc: 'CF + NER Content' },
];

const ENTITY_COLORS = {
  COLOR: { bg: 'rgba(245, 158, 11, 0.15)', text: '#fcd34d' },
  MATERIAL: { bg: 'rgba(16, 185, 129, 0.15)', text: '#6ee7b7' },
  SIZE: { bg: 'rgba(6, 182, 212, 0.15)', text: '#67e8f9' },
  FEATURE: { bg: 'rgba(99, 102, 241, 0.15)', text: '#a5b4fc' },
  CATEGORY: { bg: 'rgba(239, 68, 68, 0.15)', text: '#fca5a5' },
  BRAND: { bg: 'rgba(168, 85, 247, 0.15)', text: '#c4b5fd' },
};

function EntityBadge({ label, value }) {
  const colors = ENTITY_COLORS[label] || { bg: 'rgba(255,255,255,0.1)', text: '#ccc' };
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: '3px',
      padding: '2px 8px', borderRadius: '100px', fontSize: '10px',
      fontWeight: 600, background: colors.bg, color: colors.text,
      marginRight: '3px',
    }}>
      <span style={{ opacity: 0.5, fontSize: '8px', textTransform: 'uppercase' }}>{label}</span>
      {value}
    </span>
  );
}

function RatingStars({ rating }) {
  const full = Math.floor(rating);
  const stars = [];
  for (let i = 0; i < 5; i++) {
    stars.push(
      <span key={i} className={`star ${i < full ? '' : 'empty'}`}>★</span>
    );
  }
  return <span className="rating-stars">{stars}</span>;
}

function Recommendations() {
  const [users, setUsers] = useState([]);
  const [selectedUser, setSelectedUser] = useState('');
  const [selectedModel, setSelectedModel] = useState('hybrid');
  const [recommendations, setRecommendations] = useState(null);
  const [userHistory, setUserHistory] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadingUsers, setLoadingUsers] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchUsers(100)
      .then(data => {
        setUsers(data.users || []);
        if (data.users?.length > 0) setSelectedUser(data.users[0].user_id);
      })
      .catch(err => setError(err.message))
      .finally(() => setLoadingUsers(false));
  }, []);

  useEffect(() => {
    if (!selectedUser) return;
    setLoading(true);
    setError(null);
    Promise.all([
      fetchRecommendations(selectedUser, selectedModel, 10),
      fetchUserHistory(selectedUser),
    ])
      .then(([recs, history]) => {
        setRecommendations(recs);
        setUserHistory(history);
      })
      .catch(err => setError(err.message))
      .finally(() => setLoading(false));
  }, [selectedUser, selectedModel]);

  return (
    <div>
      <div className="page-header">
        <h2>✨ Recommendations</h2>
        <p>Generate personalized product recommendations using SVD and NLP-enhanced hybrid models</p>
      </div>

      {/* Controls */}
      <div className="user-select-section">
        <div className="form-group">
          <label>Select User</label>
          <select
            className="select"
            value={selectedUser}
            onChange={e => setSelectedUser(e.target.value)}
            disabled={loadingUsers}
            style={{ minWidth: '200px' }}
          >
            {loadingUsers ? (
              <option>Loading users...</option>
            ) : (
              users.map(u => (
                <option key={u.user_id} value={u.user_id}>
                  {u.user_id} ({u.n_ratings} ratings, avg {u.avg_rating})
                </option>
              ))
            )}
          </select>
        </div>

        <div className="form-group">
          <label>Model</label>
          <div className="model-selector">
            {MODEL_OPTIONS.map(m => (
              <button
                key={m.key}
                className={`model-btn ${selectedModel === m.key ? 'active' : ''}`}
                onClick={() => setSelectedModel(m.key)}
                title={m.desc}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {error && (
        <div className="error-message" style={{ marginBottom: 24 }}>
          <AlertCircle size={18} />
          {error}
        </div>
      )}

      <div className="charts-grid">
        {/* Recommendations */}
        <div className="card animate-in">
          <div className="card-header">
            <div className="card-title">
              <Sparkles size={18} style={{ color: 'var(--accent-primary)' }} />
              Top 10 Recommendations
            </div>
            <span className="badge purple">{selectedModel === 'hybrid' ? 'SVD + NLP' : 'SVD'}</span>
          </div>

          {loading ? (
            <div className="loading">
              <div className="spinner" />
              <span className="loading-text">Generating recommendations...</span>
            </div>
          ) : recommendations?.recommendations?.length > 0 ? (
            <div className="rec-list">
              {recommendations.recommendations.map((rec, i) => (
                <div className="rec-card" key={rec.item_id} style={{ flexDirection: 'column', alignItems: 'stretch', gap: 8 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                    <div className="rec-rank">{rec.rank}</div>
                    <div className="rec-info">
                      <div className="rec-item-id">{rec.item_id}</div>
                      <div className="rec-score">
                        <RatingStars rating={rec.predicted_rating} />
                        {rec.cf_score !== undefined && (
                          <span style={{ marginLeft: 8, fontSize: 11, color: 'var(--text-muted)' }}>
                            CF: {rec.cf_score} · NLP: {rec.content_score}
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="rec-rating">
                      <div className="value">{rec.predicted_rating}</div>
                      <div className="label">Predicted</div>
                    </div>
                  </div>
                  {/* Show entities for hybrid model */}
                  {rec.entities && Object.keys(rec.entities).length > 0 && (
                    <div style={{ paddingLeft: 48, display: 'flex', flexWrap: 'wrap', gap: 2 }}>
                      {Object.entries(rec.entities).map(([label, values]) =>
                        values.map((val, j) => (
                          <EntityBadge key={`${label}-${j}`} label={label} value={val} />
                        ))
                      )}
                    </div>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <div className="empty-state">
              <Sparkles size={40} />
              <p>No recommendations generated yet</p>
            </div>
          )}
        </div>

        {/* User History */}
        <div className="card animate-in">
          <div className="card-header">
            <div className="card-title">
              <Star size={18} style={{ color: 'var(--accent-warning)' }} />
              Rating History
            </div>
            {userHistory && (
              <span className="badge amber">
                {userHistory.n_ratings} ratings · avg {userHistory.avg_rating}
              </span>
            )}
          </div>

          {loading ? (
            <div className="loading"><div className="spinner" /></div>
          ) : userHistory?.ratings?.length > 0 ? (
            <div style={{ maxHeight: 500, overflowY: 'auto' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Product</th>
                    <th>Rating</th>
                    <th>Entities</th>
                  </tr>
                </thead>
                <tbody>
                  {userHistory.ratings.map((r, i) => (
                    <tr key={i}>
                      <td className="mono">{r.product_id}</td>
                      <td>
                        <RatingStars rating={r.rating} />
                        <span style={{ marginLeft: 6, fontSize: 12, color: 'var(--text-muted)' }}>
                          {r.rating}
                        </span>
                      </td>
                      <td>
                        {r.entities && Object.keys(r.entities).length > 0 ? (
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 2 }}>
                            {Object.entries(r.entities).map(([label, values]) =>
                              values.map((val, j) => (
                                <EntityBadge key={`${label}-${j}`} label={label} value={val} />
                              ))
                            )}
                          </div>
                        ) : (
                          <span className="badge cyan">{r.category}</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="empty-state">
              <Star size={40} />
              <p>No rating history found</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default Recommendations;



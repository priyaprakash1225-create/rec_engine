import { useState, useEffect } from 'react';
import { Search, Package, ArrowRight, AlertCircle } from 'lucide-react';
import { fetchItems, fetchSimilarItems } from '../api';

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
    }}>
      <span style={{ opacity: 0.5, fontSize: '8px', textTransform: 'uppercase' }}>{label}</span>
      {value}
    </span>
  );
}

function Explorer() {
  const [items, setItems] = useState([]);
  const [selectedItem, setSelectedItem] = useState(null);
  const [similarItems, setSimilarItems] = useState(null);
  const [loading, setLoading] = useState(true);
  const [loadingSimilar, setLoadingSimilar] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchItems(100)
      .then(data => setItems(data.items || []))
      .catch(err => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  const handleItemClick = async (itemId) => {
    setSelectedItem(itemId);
    setLoadingSimilar(true);
    setSimilarItems(null);
    try {
      const data = await fetchSimilarItems(itemId, 10);
      setSimilarItems(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingSimilar(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <h2>🔍 Item Explorer</h2>
        <p>Browse products and discover similar items using NER entity-based similarity</p>
      </div>

      {error && (
        <div className="error-message" style={{ marginBottom: 24 }}>
          <AlertCircle size={18} />
          {error}
        </div>
      )}

      <div className="charts-grid">
        {/* Items List */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Package size={18} style={{ color: 'var(--accent-info)' }} />
              Product Catalog
            </div>
            <span className="badge cyan">{items.length} items</span>
          </div>

          {loading ? (
            <div className="loading">
              <div className="spinner" />
              <span className="loading-text">Loading items...</span>
            </div>
          ) : (
            <div style={{ maxHeight: 600, overflowY: 'auto' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Product ID</th>
                    <th>Ratings</th>
                    <th>Avg</th>
                    <th>Category</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {items.map(item => (
                    <tr
                      key={item.product_id}
                      onClick={() => handleItemClick(item.product_id)}
                      style={{
                        cursor: 'pointer',
                        background: selectedItem === item.product_id
                          ? 'rgba(99, 102, 241, 0.08)' : 'transparent',
                      }}
                    >
                      <td className="mono">{item.product_id}</td>
                      <td>{item.n_ratings}</td>
                      <td>
                        <span style={{
                          color: item.avg_rating >= 4 ? 'var(--accent-success)'
                            : item.avg_rating >= 3 ? 'var(--accent-warning)' : 'var(--accent-danger)',
                          fontWeight: 600,
                        }}>
                          {item.avg_rating}
                        </span>
                      </td>
                      <td><span className="badge cyan" style={{ fontSize: 10 }}>{item.category}</span></td>
                      <td><ArrowRight size={14} style={{ opacity: 0.3 }} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Similar Items */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Search size={18} style={{ color: 'var(--accent-secondary)' }} />
              Similar Items
            </div>
            <span className="badge purple">NER Similarity</span>
          </div>

          {!selectedItem ? (
            <div className="empty-state">
              <Search size={48} />
              <p>Select a product to find similar items</p>
            </div>
          ) : loadingSimilar ? (
            <div className="loading">
              <div className="spinner" />
              <span className="loading-text">Finding similar items...</span>
            </div>
          ) : similarItems?.similar_items?.length > 0 ? (
            <div className="rec-list">
              <div style={{
                padding: '12px 16px', background: 'rgba(99, 102, 241, 0.08)',
                borderRadius: 'var(--radius-sm)', marginBottom: 8, fontSize: 13,
              }}>
                <span style={{ color: 'var(--text-muted)' }}>Similar to: </span>
                <span className="mono" style={{ color: 'var(--accent-info)' }}>{selectedItem}</span>
                {similarItems.entities && (
                  <div style={{ marginTop: 6, display: 'flex', flexWrap: 'wrap', gap: 3 }}>
                    {Object.entries(similarItems.entities).map(([label, values]) =>
                      values.map((val, i) => (
                        <EntityBadge key={`${label}-${i}`} label={label} value={val} />
                      ))
                    )}
                  </div>
                )}
              </div>
              {similarItems.similar_items.map((item, i) => (
                <div
                  className="rec-card"
                  key={item.item_id}
                  onClick={() => handleItemClick(item.item_id)}
                  style={{ cursor: 'pointer', flexDirection: 'column', alignItems: 'stretch', gap: 6 }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                    <div className="rec-rank">{i + 1}</div>
                    <div className="rec-info">
                      <div className="rec-item-id">{item.item_id}</div>
                    </div>
                    <div className="rec-rating">
                      <div className="value" style={{ fontSize: 16 }}>
                        {(item.similarity * 100).toFixed(1)}%
                      </div>
                      <div className="label">Similarity</div>
                    </div>
                  </div>
                  {item.entities && Object.keys(item.entities).length > 0 && (
                    <div style={{ paddingLeft: 48, display: 'flex', flexWrap: 'wrap', gap: 3 }}>
                      {Object.entries(item.entities).map(([label, values]) =>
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
              <Package size={40} />
              <p>No similar items found</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default Explorer;



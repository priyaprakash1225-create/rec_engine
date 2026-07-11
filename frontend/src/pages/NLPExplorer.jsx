import { useState, useEffect } from 'react';
import { Wand2, Tag, ArrowRight, AlertCircle, Sparkles, Cpu } from 'lucide-react';
import { extractEntities, fetchItems, fetchSimilarItems } from '../api';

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
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: '4px',
        padding: '4px 10px',
        borderRadius: '100px',
        fontSize: '11px',
        fontWeight: 600,
        background: colors.bg,
        color: colors.text,
        marginRight: '4px',
        marginBottom: '4px',
      }}
    >
      <span style={{ opacity: 0.6, fontSize: '9px', textTransform: 'uppercase' }}>{label}</span>
      {value}
    </span>
  );
}

function EntityList({ entities }) {
  if (!entities || Object.keys(entities).length === 0) {
    return <span style={{ color: 'var(--text-muted)', fontSize: 12 }}>No entities extracted</span>;
  }
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '2px' }}>
      {Object.entries(entities).map(([label, values]) =>
        values.map((val, i) => <EntityBadge key={`${label}-${i}`} label={label} value={val} />)
      )}
    </div>
  );
}

function NLPExplorer() {
  const [inputText, setInputText] = useState(
    'Sony black wireless bluetooth headphones with noise-canceling and leather ear cushions'
  );
  const [extractionResult, setExtractionResult] = useState(null);
  const [extracting, setExtracting] = useState(false);
  const [items, setItems] = useState([]);
  const [selectedItem, setSelectedItem] = useState(null);
  const [similarItems, setSimilarItems] = useState(null);
  const [loadingItems, setLoadingItems] = useState(true);
  const [loadingSimilar, setLoadingSimilar] = useState(false);
  const [error, setError] = useState(null);

  // Load items on mount
  useEffect(() => {
    fetchItems(100)
      .then(data => setItems(data.items || []))
      .catch(err => setError(err.message))
      .finally(() => setLoadingItems(false));
  }, []);

  const handleExtract = async () => {
    if (!inputText.trim()) return;
    setExtracting(true);
    setError(null);
    try {
      const result = await extractEntities(inputText);
      setExtractionResult(result);
    } catch (err) {
      setError(err.message);
    } finally {
      setExtracting(false);
    }
  };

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
        <h2>🧠 NLP Catalog Extractor</h2>
        <p>Extract structured product attributes from unstructured text using spaCy NER</p>
      </div>

      {error && (
        <div className="error-message" style={{ marginBottom: 24 }}>
          <AlertCircle size={18} />
          {error}
        </div>
      )}

      {/* Live Extraction Demo */}
      <div className="card animate-in" style={{ marginBottom: 24 }}>
        <div className="card-header">
          <div className="card-title">
            <Wand2 size={18} style={{ color: 'var(--accent-primary)' }} />
            Live Entity Extraction
          </div>
          <span className="badge purple">spaCy NER</span>
        </div>

        <div style={{ marginBottom: 16 }}>
          <label style={{
            display: 'block', marginBottom: 6, fontSize: 12,
            fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase',
            letterSpacing: '0.06em',
          }}>
            Product Description
          </label>
          <div style={{ display: 'flex', gap: 8 }}>
            <input
              type="text"
              value={inputText}
              onChange={e => setInputText(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && handleExtract()}
              placeholder="Enter a product description..."
              style={{
                flex: 1, padding: '10px 14px', borderRadius: 'var(--radius-sm)',
                background: 'var(--bg-secondary)', border: '1px solid var(--border-color)',
                color: 'var(--text-primary)', fontSize: 14, fontFamily: 'inherit',
                outline: 'none', transition: 'border-color var(--transition-base)',
              }}
            />
            <button className="btn btn-primary" onClick={handleExtract} disabled={extracting}>
              {extracting ? <div className="spinner" style={{ width: 16, height: 16, borderWidth: 2 }} /> : <Wand2 size={16} />}
              Extract
            </button>
          </div>
        </div>

        {/* Result */}
        {extractionResult && (
          <div style={{ display: 'flex', gap: 24, flexWrap: 'wrap' }}>
            {/* Raw text */}
            <div style={{ flex: '1 1 300px' }}>
              <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: 8, letterSpacing: '0.06em' }}>
                Input Text
              </div>
              <div style={{
                padding: 16, background: 'rgba(0,0,0,0.2)', borderRadius: 'var(--radius-sm)',
                fontFamily: 'monospace', fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.6,
              }}>
                {extractionResult.text}
              </div>
            </div>

            {/* Extracted entities */}
            <div style={{ flex: '1 1 300px' }}>
              <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: 8, letterSpacing: '0.06em' }}>
                Extracted Entities ({extractionResult.total_entities})
              </div>
              <div style={{
                padding: 16, background: 'rgba(99, 102, 241, 0.05)',
                border: '1px solid var(--border-active)', borderRadius: 'var(--radius-sm)',
              }}>
                <EntityList entities={extractionResult.entities} />
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="charts-grid">
        {/* Item Catalog with Entities */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Tag size={18} style={{ color: 'var(--accent-info)' }} />
              Product Catalog — Entity View
            </div>
            <span className="badge cyan">{items.length} items</span>
          </div>

          {loadingItems ? (
            <div className="loading">
              <div className="spinner" />
              <span className="loading-text">Loading items...</span>
            </div>
          ) : (
            <div style={{ maxHeight: 550, overflowY: 'auto' }}>
              {items.map(item => (
                <div
                  key={item.product_id}
                  onClick={() => handleItemClick(item.product_id)}
                  style={{
                    padding: '12px 14px',
                    borderBottom: '1px solid var(--border-color)',
                    cursor: 'pointer',
                    transition: 'background var(--transition-fast)',
                    background: selectedItem === item.product_id
                      ? 'rgba(99, 102, 241, 0.08)' : 'transparent',
                  }}
                  onMouseOver={e => { if (selectedItem !== item.product_id) e.currentTarget.style.background = 'var(--bg-glass)'; }}
                  onMouseOut={e => { if (selectedItem !== item.product_id) e.currentTarget.style.background = 'transparent'; }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <span className="mono" style={{ fontSize: 12 }}>{item.product_id}</span>
                    <ArrowRight size={12} style={{ opacity: 0.3 }} />
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 6 }}>
                    {item.description?.slice(0, 80)}
                  </div>
                  <EntityList entities={item.entities} />
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Similar Items by NER */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Sparkles size={18} style={{ color: 'var(--accent-secondary)' }} />
              Similar by Entities
            </div>
            <span className="badge purple">NER Similarity</span>
          </div>

          {!selectedItem ? (
            <div className="empty-state">
              <Cpu size={48} />
              <p>Select a product to find items with similar attributes</p>
            </div>
          ) : loadingSimilar ? (
            <div className="loading">
              <div className="spinner" />
            </div>
          ) : similarItems?.similar_items?.length > 0 ? (
            <div className="rec-list">
              {/* Source item */}
              <div style={{
                padding: '12px 16px', background: 'rgba(99, 102, 241, 0.08)',
                borderRadius: 'var(--radius-sm)', marginBottom: 8,
              }}>
                <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>Source Item</div>
                <span className="mono" style={{ fontSize: 13, color: 'var(--accent-info)' }}>
                  {selectedItem}
                </span>
                <div style={{ marginTop: 8 }}>
                  <EntityList entities={similarItems.entities} />
                </div>
              </div>

              {similarItems.similar_items.map((item, i) => (
                <div
                  className="rec-card"
                  key={item.item_id}
                  onClick={() => handleItemClick(item.item_id)}
                  style={{ cursor: 'pointer', flexDirection: 'column', alignItems: 'stretch', gap: 8 }}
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
                  <div style={{ paddingLeft: 48 }}>
                    <EntityList entities={item.entities} />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="empty-state">
              <Tag size={40} />
              <p>No similar items found</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default NLPExplorer;



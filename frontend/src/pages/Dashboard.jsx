import { useState, useEffect } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar,
  PieChart, Pie, Cell,
} from 'recharts';
import { Users, Package, Database, TrendingUp, AlertCircle, Wand2, Tag } from 'lucide-react';
import { fetchMetadata, fetchModelComparison } from '../api';

function Dashboard() {
  const [metadata, setMetadata] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function load() {
      try {
        const [meta, comp] = await Promise.all([
          fetchMetadata(),
          fetchModelComparison(),
        ]);
        setMetadata(meta);
        setComparison(comp);
      } catch (err) {
        setError(err.message + ' — Make sure the backend is running (uvicorn backend.main:app --port 8000)');
      } finally {
        setLoading(false);
      }
    }
    load();
  }, []);

  if (loading) {
    return (
      <div className="loading">
        <div className="spinner" />
        <span className="loading-text">Loading dashboard data...</span>
      </div>
    );
  }

  if (error) {
    return (
      <div className="error-message">
        <AlertCircle size={20} />
        {error}
      </div>
    );
  }

  const models = comparison?.models || [];
  const nlpStats = metadata?.nlp_stats || {};

  // Rating chart data
  const ratingChartData = models.map(m => ({
    name: m.model,
    RMSE: m.RMSE,
    MAE: m.MAE,
  }));

  // Radar chart data
  const radarData = [
    { metric: 'Precision@10', ...Object.fromEntries(models.map(m => [m.model, m['Precision@10'] || 0])) },
    { metric: 'Recall@10', ...Object.fromEntries(models.map(m => [m.model, m['Recall@10'] || 0])) },
    { metric: 'NDCG@10', ...Object.fromEntries(models.map(m => [m.model, m['NDCG@10'] || 0])) },
    { metric: 'Coverage', ...Object.fromEntries(models.map(m => [m.model, m.Coverage || 0])) },
  ];

  const radarColors = ['#6366f1', '#10b981'];

  // NLP entity distribution for pie chart
  const entityCounts = nlpStats.entity_counts || {};
  const pieData = Object.entries(entityCounts)
    .filter(([_, v]) => v > 0)
    .map(([label, count]) => ({ name: label, value: count }));
  const PIE_COLORS = ['#fcd34d', '#6ee7b7', '#67e8f9', '#a5b4fc', '#fca5a5', '#c4b5fd'];

  const findBest = (key, lower = true) => {
    if (!models.length) return null;
    return models.reduce((best, m) =>
      lower ? (m[key] < best[key] ? m : best) : (m[key] > best[key] ? m : best)
    );
  };

  return (
    <div>
      <div className="page-header">
        <h2>📊 Model Dashboard</h2>
        <p>Overview of dataset statistics, NLP extraction results, and model performance</p>
      </div>

      {/* Stats Cards */}
      <div className="stats-grid">
        <div className="stat-card animate-in">
          <div className="stat-icon purple"><Users size={20} /></div>
          <div className="stat-value">{metadata?.n_users?.toLocaleString() || '—'}</div>
          <div className="stat-label">Total Users</div>
        </div>
        <div className="stat-card animate-in">
          <div className="stat-icon green"><Package size={20} /></div>
          <div className="stat-value">{metadata?.n_items?.toLocaleString() || '—'}</div>
          <div className="stat-label">Total Items</div>
        </div>
        <div className="stat-card animate-in">
          <div className="stat-icon amber"><Database size={20} /></div>
          <div className="stat-value">{metadata?.n_train?.toLocaleString() || '—'}</div>
          <div className="stat-label">Training Samples</div>
        </div>
        <div className="stat-card animate-in">
          <div className="stat-icon cyan"><Wand2 size={20} /></div>
          <div className="stat-value">
            {nlpStats.items_with_entities || '—'}
          </div>
          <div className="stat-label">
            Items with Entities ({nlpStats.coverage ? `${(nlpStats.coverage * 100).toFixed(0)}%` : '—'})
          </div>
        </div>
      </div>

      {/* NLP Stats + Entity Distribution */}
      <div className="charts-grid" style={{ marginBottom: 24 }}>
        <div className="card animate-in">
          <div className="card-header">
            <div className="card-title">
              <Wand2 size={18} style={{ color: 'var(--accent-primary)' }} />
              NLP Entity Extraction Summary
            </div>
            <span className="badge purple">spaCy NER</span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(140px, 1fr))', gap: 12, padding: '4px 0' }}>
            {Object.entries(entityCounts).map(([label, count]) => {
              const vocabSize = nlpStats.vocabulary_sizes?.[label] || 0;
              return (
                <div key={label} style={{
                  padding: 12, background: 'var(--bg-glass)', borderRadius: 'var(--radius-sm)',
                  border: '1px solid var(--border-color)',
                }}>
                  <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 600, letterSpacing: '0.06em', marginBottom: 4 }}>
                    {label}
                  </div>
                  <div style={{ fontSize: 22, fontWeight: 700, color: 'var(--text-primary)' }}>
                    {count}
                  </div>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                    {vocabSize} unique values
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="card animate-in">
          <div className="card-header">
            <div className="card-title">
              <Tag size={18} style={{ color: 'var(--accent-success)' }} />
              Entity Distribution
            </div>
          </div>
          <ResponsiveContainer width="100%" height={250}>
            <PieChart>
              <Pie
                data={pieData}
                cx="50%"
                cy="50%"
                innerRadius={50}
                outerRadius={90}
                dataKey="value"
                label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}
                labelLine={false}
              >
                {pieData.map((_, i) => (
                  <Cell key={i} fill={PIE_COLORS[i % PIE_COLORS.length]} />
                ))}
              </Pie>
              <Tooltip
                contentStyle={{
                  background: '#111827',
                  border: '1px solid rgba(255,255,255,0.1)',
                  borderRadius: '8px',
                }}
              />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Model Comparison Charts */}
      <div className="charts-grid">
        <div className="card animate-in">
          <div className="card-header">
            <div className="card-title">Rating Prediction Accuracy</div>
            <span className="badge purple">Lower is Better</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={ratingChartData} barGap={8}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
              <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 12 }} axisLine={{ stroke: 'rgba(255,255,255,0.1)' }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 12 }} axisLine={{ stroke: 'rgba(255,255,255,0.1)' }} />
              <Tooltip contentStyle={{ background: '#111827', border: '1px solid rgba(255,255,255,0.1)', borderRadius: '8px' }} />
              <Legend />
              <Bar dataKey="RMSE" fill="#6366f1" radius={[4, 4, 0, 0]} />
              <Bar dataKey="MAE" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="card animate-in">
          <div className="card-header">
            <div className="card-title">Ranking Metrics Comparison</div>
            <span className="badge green">Higher is Better</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="rgba(255,255,255,0.08)" />
              <PolarAngleAxis dataKey="metric" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <PolarRadiusAxis tick={{ fill: '#64748b', fontSize: 10 }} axisLine={false} />
              {models.map((m, i) => (
                <Radar
                  key={m.model}
                  name={m.model}
                  dataKey={m.model}
                  stroke={radarColors[i % radarColors.length]}
                  fill={radarColors[i % radarColors.length]}
                  fillOpacity={0.15}
                  strokeWidth={2}
                />
              ))}
              <Legend />
              <Tooltip contentStyle={{ background: '#111827', border: '1px solid rgba(255,255,255,0.1)', borderRadius: '8px' }} />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Comparison Table */}
      <div className="card animate-in" style={{ marginTop: 24 }}>
        <div className="card-header">
          <div className="card-title">📋 Detailed Model Comparison</div>
        </div>
        <div className="comparison-table">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>RMSE ↓</th>
                <th>MAE ↓</th>
                <th>Precision@10 ↑</th>
                <th>Recall@10 ↑</th>
                <th>NDCG@10 ↑</th>
                <th>Coverage ↑</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m, i) => (
                <tr key={i}>
                  <td><span className="badge purple">{m.model}</span></td>
                  <td className={findBest('RMSE', true)?.model === m.model ? 'best-value' : ''}>
                    {m.RMSE}
                    <div className="metric-bar">
                      <div className="metric-bar-fill" style={{ width: `${Math.max(5, (1 - m.RMSE / 2) * 100)}%` }} />
                    </div>
                  </td>
                  <td className={findBest('MAE', true)?.model === m.model ? 'best-value' : ''}>{m.MAE}</td>
                  <td className={findBest('Precision@10', false)?.model === m.model ? 'best-value' : ''}>{m['Precision@10']}</td>
                  <td className={findBest('Recall@10', false)?.model === m.model ? 'best-value' : ''}>{m['Recall@10']}</td>
                  <td className={findBest('NDCG@10', false)?.model === m.model ? 'best-value' : ''}>{m['NDCG@10']}</td>
                  <td className={findBest('Coverage', false)?.model === m.model ? 'best-value' : ''}>{m.Coverage}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export default Dashboard;



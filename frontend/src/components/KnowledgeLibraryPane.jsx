import React, { useMemo, useState } from 'react';
import {
  Check,
  File,
  FolderOpen,
  Image,
  PanelLeftOpen,
  RefreshCw,
  Search,
} from 'lucide-react';
import { documentRevision, escapeHtml, etlStageLabel } from '../utils.js';

export default function KnowledgeLibraryPane({
  documents,
  selectedDocId,
  onSelectDocument,
  onRefreshDocuments,
  sidebarCollapsed,
  onToggleSidebar,
}) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState('all');
  const filteredDocuments = useMemo(() => documents.filter((doc) => {
    const revision = documentRevision(doc);
    const matchesQuery = !query.trim() || [doc.title, doc.metadata?.sync_source, doc.metadata?.sync_external_id].some((value) => String(value || '').toLowerCase().includes(query.trim().toLowerCase()));
    const matchesFilter = filter === 'all'
      || (filter === 'published' && revision.status === 'published')
      || (filter === 'processing' && revision.status === 'indexing');
    return matchesQuery && matchesFilter;
  }), [documents, filter, query]);

  return (
    <section className="management-pane library-pane">
      <header className="management-header">
        <div className="management-title">
          {sidebarCollapsed && (
            <button className="icon-button" onClick={onToggleSidebar} title="展开侧栏" aria-label="展开侧栏">
              <PanelLeftOpen size={17} />
            </button>
          )}
          <div><span>知识资产</span><h1>文件库</h1></div>
        </div>
        <div className="management-header-actions">
          <label className="management-search">
            <Search size={15} />
            <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="搜索文件或来源" />
          </label>
          <button className="icon-button" onClick={onRefreshDocuments} title="刷新文件" aria-label="刷新文件"><RefreshCw size={16} /></button>
        </div>
      </header>

      <div className="library-filter-bar">
        <div className="segmented-control" aria-label="文件筛选">
          <button className={filter === 'all' ? 'active' : ''} onClick={() => setFilter('all')}>全部</button>
          <button className={filter === 'published' ? 'active' : ''} onClick={() => setFilter('published')}>已发布</button>
          <button className={filter === 'processing' ? 'active' : ''} onClick={() => setFilter('processing')}>处理中</button>
        </div>
        <span>{filteredDocuments.length} 个文件</span>
      </div>

      <div className="library-workspace">
        <main className="library-table-wrap">
          <div className="library-table-head">
            <span>名称</span><span>状态</span><span>管理版本</span><span>知识来源</span><span>分块</span>
          </div>
          <div className="library-table-body">
            {filteredDocuments.map((doc) => {
              const revision = documentRevision(doc);
              const selected = doc.document_id === selectedDocId;
              const isImage = /\.(png|jpe?g|webp|gif)$/i.test(doc.title || '');
              const Icon = isImage ? Image : File;
              return (
                <button
                  key={doc.document_id}
                  className={`library-row${selected ? ' selected' : ''}`}
                  onClick={() => onSelectDocument(doc.document_id)}
                >
                  <span className="library-file-name"><span className="file-type-icon"><Icon size={17} /></span><strong>{escapeHtml(doc.title || '未命名文件')}</strong></span>
                  <span><em className={`status-label status-${statusClass(revision.status)}`}>{etlStageLabel(revision.status)}</em></span>
                  <span>v{doc.version_no}</span>
                  <span className="library-source" title={doc.metadata?.sync_external_id || ''}>{doc.metadata?.sync_source || doc.metadata?.source || '—'}</span>
                  <span>{doc.chunk_count || 0}</span>
                  {selected && <Check className="library-row-check" size={15} />}
                </button>
              );
            })}
            {!filteredDocuments.length && (
              <div className="management-empty"><FolderOpen size={28} /><strong>没有匹配的文件</strong></div>
            )}
          </div>
        </main>
      </div>
    </section>
  );
}

function statusClass(status) {
  return String(status || 'unknown').toLowerCase().replace(/[^a-z0-9_-]/g, '-');
}

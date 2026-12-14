import React, { useEffect, useMemo, useState } from 'react';
import {
  ArchiveRestore,
  CheckCircle2,
  GitCompare,
  PanelLeftOpen,
  RefreshCw,
  Rocket,
  Search,
} from 'lucide-react';
import { documentRevision, escapeHtml, etlStageLabel } from '../utils.js';

export default function VersionManagementPane({
  documents,
  selectedDocId,
  docManageResult,
  onSelectDocument,
  onRefreshDocuments,
  onSetDocumentStatus,
  onUpdateRollout,
  onCompareVersion,
  onRollback,
  versionInFlight,
  versionRetryAvailable,
  versionJobStatus,
  onRetryVersion,
  sidebarCollapsed,
  onToggleSidebar,
}) {
  const [query, setQuery] = useState('');
  const [rolloutPercent, setRolloutPercent] = useState(100);
  const selected = documents.find((doc) => doc.document_id === selectedDocId) || null;
  const filtered = useMemo(() => documents.filter((doc) => !query.trim() || String(doc.title || '').toLowerCase().includes(query.trim().toLowerCase())), [documents, query]);
  const revision = selected ? documentRevision(selected) : null;

  useEffect(() => {
    setRolloutPercent(Number(selected?.rollout_percent ?? 100));
  }, [selected?.document_id, selected?.rollout_percent]);

  const otherVersions = selected ? documents.filter((doc) =>
    doc.document_id !== selectedDocId && (doc.version_group_uid || doc.document_id) === (selected.version_group_uid || selectedDocId)
  ).sort((left, right) => right.version_no - left.version_no) : [];

  return (
    <section className="management-pane version-management-pane">
      <header className="management-header">
        <div className="management-title">
          {sidebarCollapsed && <button className="icon-button" onClick={onToggleSidebar} title="展开侧栏" aria-label="展开侧栏"><PanelLeftOpen size={17} /></button>}
          <div><span>发布控制</span><h1>版本管理</h1></div>
        </div>
        <div className="management-header-actions">
          <label className="management-search"><Search size={15} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="搜索文档" /></label>
          <button className="icon-button" onClick={onRefreshDocuments} title="刷新版本" aria-label="刷新版本"><RefreshCw size={16} /></button>
        </div>
      </header>

      <div className="version-workspace">
        <aside className="version-document-list">
          <div className="version-list-heading"><span>文档</span><em>{filtered.length}</em></div>
          {filtered.map((doc) => {
            const itemRevision = documentRevision(doc);
            return (
              <button key={doc.document_id} className={doc.document_id === selectedDocId ? 'active' : ''} onClick={() => onSelectDocument(doc.document_id)} disabled={versionInFlight}>
                <strong>{escapeHtml(doc.title || '未命名文档')}</strong>
                <span><em className={`status-label status-${statusClass(itemRevision.status)}`}>{etlStageLabel(itemRevision.status)}</em><small>v{doc.version_no}</small><small>{doc.rollout_percent}%</small></span>
              </button>
            );
          })}
        </aside>

        <main className="version-editor">
          {!selected ? (
            <div className="management-empty"><GitCompare size={30} /><strong>选择一个文档管理版本</strong></div>
          ) : (
            <>
              <div className="version-editor-title">
                <div><span>当前文档</span><h2>{escapeHtml(selected.title || '未命名文档')}</h2><p>索引 {revision.revision} · 管理版本 v{selected.version_no} · {selected.chunk_count || 0} 分块</p></div>
                <em className={`status-label large status-${statusClass(revision.status)}`}>{etlStageLabel(revision.status)}</em>
              </div>

              <section className="version-operation-band">
                <div><span>发布状态</span><strong>{revision.status === 'published' ? '线上生效' : '未发布'}</strong></div>
                <div className="version-actions"><button onClick={() => onSetDocumentStatus('publish')} disabled={versionInFlight}><Rocket size={15} />发布</button><button onClick={() => onSetDocumentStatus('unpublish')} disabled={versionInFlight}>下线</button></div>
              </section>

              <section className="version-operation-band rollout-band">
                <div><span>灰度比例</span><strong>{rolloutPercent}%</strong></div>
                <div className="rollout-control"><input id="rolloutPercent" type="range" min="0" max="100" value={rolloutPercent} onChange={(event) => setRolloutPercent(Number(event.target.value))} disabled={versionInFlight} /><button onClick={onUpdateRollout} disabled={versionInFlight}>应用灰度</button></div>
              </section>

              <section className="version-history">
                <div className="version-section-heading"><div><span>文档来源</span><h2>{selected.metadata?.sync_source || selected.metadata?.source || '知识库'}</h2></div></div>
                {selected.metadata?.sync_external_id && <p className="workbench-status">{selected.metadata.sync_external_id}
                  {selected.metadata.ingestion?.source_revision && ` · 索引内容来自修订 ${selected.metadata.ingestion.source_revision}`}
                  {' · 内容变更由源系统同步'}</p>}
                {otherVersions.length > 0 && (
                  <div className="version-editor-actions">
                    {otherVersions.map((doc) => (
                      <button key={doc.document_id} onClick={() => onCompareVersion(doc.document_id)} disabled={versionInFlight}>
                        <GitCompare size={15} />与 v{doc.version_no} 对比
                      </button>
                    ))}
                    <button onClick={onRollback} disabled={versionInFlight}><ArchiveRestore size={15} />回滚至当前版本</button>
                  </div>
                )}
              </section>
              <div className="version-result"><CheckCircle2 size={15} /><span>{docManageResult}</span></div>
              {versionRetryAvailable && <button onClick={onRetryVersion} disabled={versionInFlight}><RefreshCw size={15} />{['failed', 'cancelled'].includes(versionJobStatus) ? '重试更新任务' : '继续查看进度'}</button>}
            </>
          )}
        </main>
      </div>
    </section>
  );
}

function statusClass(status) {
  return String(status || 'unknown').toLowerCase().replace(/[^a-z0-9_-]/g, '-');
}

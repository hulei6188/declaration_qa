import React, { useState, useEffect, useRef } from 'react';
import Sidebar from './components/Sidebar.jsx';
import ChatPane from './components/ChatPane.jsx';
import EvaluationPane from './components/EvaluationPane.jsx';
import KnowledgeLibraryPane from './components/KnowledgeLibraryPane.jsx';
import VersionManagementPane from './components/VersionManagementPane.jsx';
import {
  DEFAULT_CONTEXT,
  buildChatRequest,
  startChatStream,
  readSSE,
  fetchSessions,
  fetchSession,
  fetchAgentRun,
  deleteSession,
  fetchDocuments,
  uploadTextDocument,
  uploadFileDocuments,
  setDocumentStatus,
  updateRollout,
  createVersion,
  compareVersion,
  rollbackDocument,
  fetchIndexJob,
  retryIndexJob,
  sendFeedback,
  etlStageLabel,
  compactJson,
  formatJobProgress,
  jobEtl,
  documentRevision,
  createToolTrace,
  reduceToolTrace,
  traceFromAgentRun,
  INDEX_JOB_MAX_ATTEMPTS,
  sleep,
} from './utils.js';

export default function App() {
  const [theme, setTheme] = useState(initialTheme);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(initialSidebarCollapsed);
  const [activeView, setActiveView] = useState('chat');

  // ---- 请求上下文 ----
  const [ctx] = useState(DEFAULT_CONTEXT);

  // ---- 聊天 ----
  const [sessionId, setSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [streaming, setStreaming] = useState(false);
  const [sendState, setSendState] = useState('');
  const assistantRef = useRef(null);

  // ---- 时间线与审计 ----
  const [timeline, setTimeline] = useState([]);
  const [audit, setAudit] = useState({ intent: '-', auditId: '-', refused: '-' });
  const [feedbackResult, setFeedbackResult] = useState('');

  // ---- 会话 ----
  const [sessions, setSessions] = useState([]);

  // ---- 文档 ----
  const [documents, setDocuments] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState(null);
  const [latestVersionId, setLatestVersionId] = useState(null);
  const [docManageResult, setDocManageResult] = useState('选择文档后可发布、灰度、创建新版本或回滚。');
  const [versionInFlight, setVersionInFlight] = useState(false);
  const [versionJobId, setVersionJobId] = useState('');
  const [versionJobStatus, setVersionJobStatus] = useState('');

  // ---- 上传 ----
  const [uploadItems, setUploadItems] = useState([]);
  const [uploadResult, setUploadResult] = useState('支持单文件、批量文件和文本内容入库。');
  const [uploadInFlight, setUploadInFlight] = useState(false);

  // ---- 初始化 ----
  useEffect(() => {
    loadSessions();
    loadDocuments();
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem('my-agent-theme', theme);
  }, [theme]);

  useEffect(() => {
    window.localStorage.setItem('my-agent-sidebar-collapsed', String(sidebarCollapsed));
  }, [sidebarCollapsed]);

  // ---- 聊天 ----
  async function sendMessage(query, queryImage) {
    const userMsg = {
      role: 'user',
      content: query,
      attachments: queryImage ? [queryImage] : [],
    };
    setMessages((prev) => [...prev, userMsg]);
    const assistantMsg = {
      role: 'assistant',
      content: '',
      sources: [],
      toolTrace: createToolTrace(),
    };
    setMessages((prev) => [...prev, assistantMsg]);
    assistantRef.current = '';
    setStreaming(true);
    setSendState('正在连接服务…');
    setTimeline([]);
    setFeedbackResult('');

    try {
      const body = buildChatRequest(query, sessionId, ctx, queryImage);
      const response = await startChatStream(body);
      if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);

      for await (const { event, data } of readSSE(response.body)) {
        const phase = streamPhaseLabel(event, data);
        if (phase !== null) setSendState(phase);
        if (['agent_decision', 'tool_executed', 'agent_observation', 'answer_generated', 'done', 'error'].includes(event)) {
          setMessages((prev) => updateLastAssistantTrace(prev, event, data));
        }
        if (event === 'token') {
          assistantRef.current += (data.content || '');
          setMessages((prev) => {
            const next = [...prev];
            next[next.length - 1] = { ...next[next.length - 1], content: assistantRef.current };
            return next;
          });
        } else if (event === 'sources') {
          const items = data.items || [];
          setMessages((prev) => attachSourcesToLastAssistant(prev, items));
          addTimeline(event, { count: (data.items || []).length });
        } else if (event === 'done') {
          setSessionId(data.session_id || sessionId);
          setAudit({
            intent: [data.route, data.intent].filter(Boolean).join(' / ') || '-',
            auditId: data.audit_id || '-',
            refused: data.refused ? (data.refuse_reason || '是') : '否',
          });
          addTimeline(event, data);
          loadSessions();
        } else {
          addTimeline(event, data);
        }
        if (['done', 'error'].includes(event)) break;
      }
    } catch (e) {
      setMessages((prev) => {
        const next = [...prev];
        next[next.length - 1] = {
          ...next[next.length - 1],
          content: (next[next.length - 1].content || '') + `\n请求失败：${e.message}`,
          toolTrace: reduceToolTrace(next[next.length - 1].toolTrace, 'error', { message: e.message }),
        };
        return next;
      });
      addTimeline('error', { message: e.message });
    } finally {
      setStreaming(false);
      setSendState('');
    }
  }

  function addTimeline(event, data) {
    setTimeline((prev) => [{ event, data: compactJson(data) }, ...prev]);
  }

  // ---- 会话 ----
  async function loadSessions() {
    try {
      const list = await fetchSessions(ctx.userId);
      setSessions(list || []);
    } catch { /* 忽略 */ }
  }

  function clearChat() {
    setSessionId(null);
    setMessages([]);
    setTimeline([]);
    setAudit({ intent: '-', auditId: '-', refused: '-' });
    setFeedbackResult('');
    setSendState('');
  }

  function openView(view) {
    setActiveView(view);
    if (window.matchMedia?.('(max-width: 860px)').matches) setSidebarCollapsed(true);
  }

  function startNewChat() {
    clearChat();
    openView('chat');
  }

  async function loadSession(sid) {
    try {
      const session = await fetchSession(sid, ctx.userId);
      setSessionId(session.session_id);
      setMessages(
        (session.messages || []).map((m) => ({
          role: m.role === 'user' ? 'user' : 'assistant',
          content: m.content || '',
          attachments: m.role === 'user' ? (m.attachments || []) : [],
          sources: m.role === 'user' ? [] : (m.sources || []),
          runId: m.role === 'user' ? '' : (m.run_id || ''),
          toolTrace: null,
        }))
      );
      setTimeline([]);
      setAudit({ intent: '-', auditId: '-', refused: '-' });
      setFeedbackResult('');
      setActiveView('chat');
      if (window.matchMedia?.('(max-width: 860px)').matches) setSidebarCollapsed(true);

      addTimeline('session_loaded', { session_id: session.session_id, message_count: session.message_count });
    } catch (e) {
      addTimeline('session_error', { message: `HTTP ${e.message}` });
    }
  }

  async function loadToolTrace(messageIndex, runId) {
    if (!runId) return;
    setMessages((prev) => updateMessageAt(prev, messageIndex, (message) => (
      message.runId !== runId
        ? message
        : { ...message, toolTrace: { ...createToolTrace('loading'), loaded: false } }
    )));
    try {
      const run = await fetchAgentRun(runId, ctx.userId);
      setMessages((prev) => updateMessageAt(prev, messageIndex, (message) => (
        message.runId !== runId ? message : { ...message, toolTrace: traceFromAgentRun(run) }
      )));
    } catch (error) {
      setMessages((prev) => updateMessageAt(prev, messageIndex, (message) => (
        message.runId !== runId
          ? message
          : {
            ...message,
            toolTrace: {
              ...createToolTrace('failed'),
              loaded: false,
              error: `执行记录读取失败：${error.message}`,
            },
          }
      )));
    }
  }

  async function removeSession(sid) {
    const target = sessions.find((item) => item.session_id === sid);
    const label = target?.title || '该会话';
    if (!window.confirm(`确定删除「${label}」？`)) return;
    try {
      await deleteSession(sid, ctx.userId);
      setSessions((prev) => prev.filter((item) => item.session_id !== sid));
      if (sid === sessionId) {
        clearChat();
      }
      addTimeline('session_deleted', { session_id: sid });
    } catch (e) {
      addTimeline('session_delete_error', { session_id: sid, message: e.message });
    }
  }

  // ---- 文档 ----
  async function loadDocuments() {
    try {
      const docs = await fetchDocuments();
      setDocuments(docs || []);
    } catch { /* 忽略 */ }
  }

  function selectDocument(docId) {
    if (versionInFlight) return;
    setSelectedDocId(docId);
    setLatestVersionId(null);
    setVersionJobId('');
    setVersionJobStatus('');
    const doc = documents.find((d) => d.document_id === docId);
    if (doc) {
      const revision = documentRevision(doc);
      if (['failed', 'indexing'].includes(revision.status) && doc.metadata?.etl_task_id) {
        setVersionJobId(doc.metadata.etl_task_id);
        setVersionJobStatus(revision.status === 'failed' ? 'failed' : 'pending');
      }
      setDocManageResult(`已选择：${doc.title} / ${etlStageLabel(revision.status)} / v${doc.version_no} / ${revision.revision}`);
    }
  }

  async function doSetDocumentStatus(action) {
    if (!selectedDocId) { setDocManageResult('请先选择文档。'); return; }
    await runDocumentAction(() => setDocumentStatus(selectedDocId, action), '状态更新');
  }

  async function doUpdateRollout() {
    if (!selectedDocId) { setDocManageResult('请先选择文档。'); return; }
    const percent = document.getElementById('rolloutPercent')?.value || 100;
    await runDocumentAction(() => updateRollout(selectedDocId, percent), '灰度更新');
  }

  async function runDocumentAction(sendRequest, label) {
    if (versionInFlight) return;
    setVersionInFlight(true);
    setVersionJobId('');
    setVersionJobStatus('');
    setDocManageResult(`${label}任务提交中…`);
    try {
      const payload = await (await sendRequest()).json();
      setVersionJobId(payload.job_id || '');
      await finishVersionJob(payload);
    } catch (e) {
      setDocManageResult(`${label}失败：${e.message}`);
    } finally {
      setVersionInFlight(false);
    }
  }

  async function finishVersionJob(payload) {
    const job = payload.job_id
      ? await waitForJob(payload.job_id, undefined, (current) => setDocManageResult(formatJobProgress(current)))
      : { status: 'succeeded', payload };
    setVersionJobStatus(job.status);
    if (['failed', 'cancelled'].includes(job.status)) throw new Error(job.error_message || '版本索引失败');
    if (job.status !== 'succeeded') {
      setDocManageResult('任务仍在后台处理，可继续查看进度。');
      return false;
    }
    const result = { ...payload, ...job.payload };
    setLatestVersionId(result.document_id === selectedDocId ? null : result.document_id);
    if (['visibility_updated', 'rolled_back'].includes(result.outcome)) {
      setDocManageResult(`${result.outcome === 'rolled_back' ? '已回滚' : '状态已同步'}：${etlStageLabel(result.status)} · 灰度 ${result.rollout_percent}%`);
    } else if (['indexed', 'reindexed'].includes(result.outcome)) {
      setDocManageResult(`v${result.version_no} 的索引已更新，状态：${etlStageLabel(result.status)}。`);
    } else {
      setDocManageResult(result.skipped
        ? '内容和索引配置未变化，已跳过，保留已有版本。'
        : `草稿 v${result.version_no} 已完成索引，可对比并发布。`);
    }
    await loadDocuments();
    return true;
  }

  async function doCreateVersion(content, file, changeNote) {
    if (versionInFlight) return false;
    if (!selectedDocId) { setDocManageResult('请先选择文档。'); return false; }
    if (!file && !content?.trim()) { setDocManageResult('请选择更新文件或填写新版本内容。'); return false; }
    setVersionInFlight(true);
    setVersionJobId('');
    setVersionJobStatus('');
    setDocManageResult('正在提交更新并检查内容变化…');
    try {
      const res = await createVersion(selectedDocId, content, file, changeNote);
      const payload = await res.json();
      setVersionJobId(payload.job_id || '');
      return await finishVersionJob(payload);
    } catch (e) {
      setDocManageResult(`创建版本失败：${e.message}`);
      return false;
    } finally {
      setVersionInFlight(false);
    }
  }

  async function doRetryVersion() {
    if (!versionJobId || versionInFlight) return;
    setVersionInFlight(true);
    try {
      if (['failed', 'cancelled'].includes(versionJobStatus)) await retryIndexJob(versionJobId);
      await finishVersionJob({ job_id: versionJobId });
    } catch (e) {
      setDocManageResult(`版本处理失败：${e.message}`);
    } finally {
      setVersionInFlight(false);
    }
  }

  async function doCompareVersion() {
    if (!selectedDocId || !latestVersionId) {
      setDocManageResult('请先选择文档并创建新版本。');
      return;
    }
    try {
      const payload = await compareVersion(selectedDocId, latestVersionId);
      setDocManageResult(`对比完成：新增 ${payload.added.length} 条，移除 ${payload.removed.length} 条。`);
    } catch (e) {
      setDocManageResult(`对比失败：${e.message}`);
    }
  }

  async function doRollback() {
    if (!selectedDocId) { setDocManageResult('请先选择要回滚到的版本。'); return; }
    await runDocumentAction(() => rollbackDocument(selectedDocId), '回滚');
  }

  // ---- 上传 ----
  async function doUpload(title, content, files, chunkingStrategy, policyVersion) {
    if (uploadInFlight) return;
    if (!files.length && !content) {
      setUploadResult('请选择文件，或粘贴文档内容。');
      return;
    }
    if (files.length) {
      await uploadBatch(files, title, chunkingStrategy, policyVersion);
      return;
    }
    setUploadResult('文本入库中');
    setUploadInFlight(true);
    setUploadItems([{ id: `text-${Date.now()}`, name: title || '文本内容', status: 'running', message: '提交中', progress: 0, jobId: '', chunksIndexed: null }]);
    try {
      const res = await uploadTextDocument(
        title || content.split('\n')[0].trim().slice(0, 80),
        content,
        ctx.regionCode,
        policyVersion || ctx.policyVersion,
        chunkingStrategy
      );
      const payload = await res.json();
      if (payload.job_id) {
        setUploadItems((prev) => prev.map((item) => ({ ...item, jobId: payload.job_id, documentId: payload.document_id })));
        setUploadResult(`索引任务已提交：${payload.document_id}`);
        const job = await waitForJob(payload.job_id, 0);
        applyUploadJob(0, job);
        if (job.status === 'succeeded') {
          setUploadResult(job.payload?.skipped ? '内容未变化，已跳过重复入库。' : `已索引 ${job.payload?.chunks_indexed || payload.chunks_indexed || 0} 个分块`);
        } else if (['failed', 'cancelled'].includes(job.status)) {
          throw new Error(job.error_message || '索引任务失败');
        } else {
          setUploadResult('任务仍在后台处理，可继续查看进度。');
        }
      } else {
        setUploadResult(`已索引 ${payload.chunks_indexed} 个分块：${payload.document_id}`);
      }
      await loadDocuments();
    } catch (e) {
      setUploadItems((prev) => prev.map((item) => ({ ...item, status: 'failed', message: e.message })));
      setUploadResult(`上传失败：${e.message}`);
    } finally {
      setUploadInFlight(false);
    }
  }

  async function uploadBatch(files, title, strategy, policyVersion) {
    const label = document.getElementById('chunkingStrategy')?.selectedOptions[0]?.textContent || 'Chonkie 结构分块';
    const items = files.map((f, i) => ({
      id: `${f.name}-${f.size}-${f.lastModified}-${i}`,
      name: f.name,
      size: f.size,
      status: 'waiting',
      message: '准备上传',
      strategyLabel: label,
      chunksIndexed: null,
      progress: 0,
      etl: null,
      jobId: '',
      documentId: '',
    }));
    setUploadItems(items);
    setUploadInFlight(true);
    setUploadResult(`准备上传 ${items.length} 个文件`);

    try {
      setUploadItems((prev) => prev.map((it) => ({ ...it, status: 'running', message: '上传中' })));
      const res = await uploadFileDocuments(files, title, ctx.regionCode, policyVersion || ctx.policyVersion, strategy);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const batch = await res.json();
      const docs = batch.documents || [];
      if (docs.length !== items.length) throw new Error('部分文件未收到任务确认，请重新提交。');

      setUploadItems((prev) =>
        prev.map((it, i) => {
          const payload = docs[i];
          if (!payload) return it;
          return {
            ...it,
            status: 'indexing',
            message: payload.job_id ? '索引任务已提交' : '索引完成',
            jobId: payload.job_id || '',
            documentId: payload.document_id || '',
          };
        })
      );

      let failedCount = 0;
      let skippedCount = 0;
      let pendingCount = 0;
      for (let i = 0; i < docs.length; i++) {
        const payload = docs[i];
        if (!payload?.job_id) continue;
        const job = await waitForJob(payload.job_id, i);
        if (['failed', 'cancelled'].includes(job.status)) failedCount += 1;
        if (job.status === 'succeeded' && job.payload?.skipped) skippedCount += 1;
        if (!['succeeded', 'failed', 'cancelled'].includes(job.status)) pendingCount += 1;
        applyUploadJob(i, job);
      }

      if (failedCount) throw new Error(`失败 ${failedCount}/${items.length}`);
      setUploadResult(pendingCount ? `仍有 ${pendingCount} 个任务在后台处理，可继续查看进度。` : `批量处理完成，${skippedCount} 个文件无变化，已跳过。`);
      await loadDocuments();
    } catch (e) {
      setUploadItems((prev) =>
        prev.map((it) => (['waiting', 'running', 'indexing'].includes(it.status) ? { ...it, status: 'failed', message: e.message } : it))
      );
      setUploadResult(`批量入库失败：${e.message}`);
    } finally {
      setUploadInFlight(false);
    }
  }

  function applyUploadJob(index, job) {
    const failed = ['failed', 'cancelled'].includes(job.status);
    const succeeded = job.status === 'succeeded';
    setUploadItems((prev) => prev.map((item, itemIndex) => itemIndex !== index ? item : {
      ...item,
      status: failed ? 'failed' : succeeded ? 'succeeded' : 'pending',
      message: failed ? job.error_message || '处理失败' : succeeded ? job.payload?.skipped ? '无变化，已跳过' : '已入库' : formatJobProgress(job),
      chunksIndexed: job.payload?.chunks_indexed || 0,
      documentId: job.payload?.document_id || item.documentId,
      progress: succeeded ? 100 : job.progress || 0,
      etl: jobEtl(job),
    }));
  }

  async function doRetryUpload(index) {
    const item = uploadItems[index];
    if (!item?.jobId || uploadInFlight) return;
    setUploadInFlight(true);
    try {
      if (item.status === 'failed') await retryIndexJob(item.jobId);
      const job = await waitForJob(item.jobId, index);
      applyUploadJob(index, job);
      setUploadResult(job.status === 'succeeded' ? job.payload?.skipped ? '内容无变化，已跳过。' : '任务已完成。' : formatJobProgress(job));
      await loadDocuments();
    } catch (e) {
      setUploadResult(`处理失败：${e.message}`);
    } finally {
      setUploadInFlight(false);
    }
  }

  async function waitForJob(jobId, uploadIdx, onProgress) {
    let latest = { status: 'pending', progress: 0, payload: {} };
    for (let i = 0; i < INDEX_JOB_MAX_ATTEMPTS; i++) {
      try {
        const job = await fetchIndexJob(jobId);
        latest = job;
        onProgress?.(job);
        const summary = formatJobProgress(job);
        if (uploadIdx !== undefined && uploadIdx !== null) {
          setUploadItems((prev) =>
            prev.map((item, idx) => (
              idx === uploadIdx
                ? { ...item, message: summary, progress: job.progress || 0, etl: jobEtl(job) }
                : item
            ))
          );
        }
        if (['succeeded', 'failed', 'cancelled'].includes(job.status)) return job;
        if (!onProgress) setUploadResult(summary);
      } catch { /* 重试 */ }
      await sleep(1000);
    }
    return latest;
  }

  // ---- 反馈 ----
  async function doFeedback(rating) {
    if (!audit.auditId || audit.auditId === '-') {
      setFeedbackResult('暂无审计 ID。');
      return;
    }
    try {
      await sendFeedback(audit.auditId, rating);
      setFeedbackResult(rating === 'up' ? '已记录：有帮助' : '已记录：需改进');
    } catch (e) {
      setFeedbackResult(`反馈失败：${e.message}`);
    }
  }

  // ---- 渲染 ----
  return (
    <div className="app-shell" data-theme={theme}>
      <main className={`workspace${sidebarCollapsed ? ' sidebar-collapsed' : ''}`}>
        <Sidebar
          activeView={activeView}
          sessions={sessions}
          sessionId={sessionId}
          theme={theme}
          onNewChat={startNewChat}
          onViewChange={openView}
          onRefreshSessions={loadSessions}
          onLoadSession={loadSession}
          onDeleteSession={removeSession}
          onToggleTheme={() => setTheme((value) => (value === 'dark' ? 'light' : 'dark'))}
          onCollapse={() => setSidebarCollapsed(true)}
        />
        {activeView === 'chat' && <ChatPane
          messages={messages}
          streaming={streaming}
          sendState={sendState}
          sessionId={sessionId}
          onSend={sendMessage}
          audit={audit}
          feedbackResult={feedbackResult}
          onFeedback={doFeedback}
          onLoadToolTrace={loadToolTrace}
          theme={theme}
          onToggleTheme={() => setTheme((value) => (value === 'dark' ? 'light' : 'dark'))}
          sidebarCollapsed={sidebarCollapsed}
          onToggleSidebar={() => setSidebarCollapsed((value) => !value)}
        />}
        {activeView === 'library' && <KnowledgeLibraryPane
          documents={documents}
          selectedDocId={selectedDocId}
          uploadItems={uploadItems}
          uploadResult={uploadResult}
          uploadInFlight={uploadInFlight}
          onUpload={doUpload}
          onRetryUpload={doRetryUpload}
          onSelectDocument={selectDocument}
          onRefreshDocuments={loadDocuments}
          sidebarCollapsed={sidebarCollapsed}
          onToggleSidebar={() => setSidebarCollapsed((value) => !value)}
        />}
        {activeView === 'versions' && <VersionManagementPane
          documents={documents}
          selectedDocId={selectedDocId}
          docManageResult={docManageResult}
          onSelectDocument={selectDocument}
          onRefreshDocuments={loadDocuments}
          onSetDocumentStatus={doSetDocumentStatus}
          onUpdateRollout={doUpdateRollout}
          onCreateVersion={doCreateVersion}
          onCompareVersion={doCompareVersion}
          onRollback={doRollback}
          versionInFlight={versionInFlight}
          versionRetryAvailable={Boolean(versionJobId && versionJobStatus && versionJobStatus !== 'succeeded')}
          versionJobStatus={versionJobStatus}
          onRetryVersion={doRetryVersion}
          sidebarCollapsed={sidebarCollapsed}
          onToggleSidebar={() => setSidebarCollapsed((value) => !value)}
        />}
        {activeView === 'evaluation' && <EvaluationPane
          sidebarCollapsed={sidebarCollapsed}
          onToggleSidebar={() => setSidebarCollapsed((value) => !value)}
        />}
      </main>
    </div>
  );
}

function streamPhaseLabel(event, data = {}) {
  if (event === 'run_started') return '正在启动任务…';
  if (event === 'state_gated') return '正在检查当前流程…';
  if (event === 'intent_routed') return '正在识别查询意图…';
  if (event === 'agent_decision') {
    const hasTools = data.action === 'tools' || (data.tool_calls || []).length > 0;
    return hasTools ? '正在准备查询…' : '正在组织回答…';
  }
  if (event === 'tool_executed') return data.ok === false ? '正在处理查询结果…' : '正在分析查询结果…';
  if (event === 'agent_observation') return '正在分析查询结果…';
  if (event === 'sources') return '正在整理证据…';
  if (event === 'answer_generated' || event === 'token') return '正在生成回答…';
  if (event === 'done' || event === 'error') return '';
  return null;
}

function initialTheme() {
  const saved = window.localStorage.getItem('my-agent-theme');
  if (saved === 'light' || saved === 'dark') return saved;
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function initialSidebarCollapsed() {
  const saved = window.localStorage.getItem('my-agent-sidebar-collapsed');
  if (saved === 'true' || saved === 'false') return saved === 'true';
  return window.matchMedia?.('(max-width: 860px)').matches ?? false;
}

function attachSourcesToLastAssistant(messages, sources) {
  const next = [...messages];
  for (let index = next.length - 1; index >= 0; index--) {
    if (next[index]?.role !== 'assistant') continue;
    next[index] = { ...next[index], sources: sources || [] };
    break;
  }
  return next;
}

function updateLastAssistantTrace(messages, event, data) {
  const next = [...messages];
  for (let index = next.length - 1; index >= 0; index -= 1) {
    if (next[index]?.role !== 'assistant') continue;
    const toolTrace = reduceToolTrace(next[index].toolTrace, event, data);
    next[index] = {
      ...next[index],
      runId: toolTrace.runId || next[index].runId || '',
      toolTrace,
    };
    break;
  }
  return next;
}

function updateMessageAt(messages, index, updater) {
  if (index < 0 || index >= messages.length) return messages;
  const next = [...messages];
  next[index] = updater(next[index]);
  return next;
}

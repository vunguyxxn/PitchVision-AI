import { useEffect, useState, type ReactNode } from 'react';
import { askJobAnalyst, getJobMarkdown } from '../api/client';
import type { AnalystAnswer, MatchReport } from '../types/matchReport';

const QUICK_QUESTIONS = [
  'Đội nào kiểm soát bóng tốt hơn?',
  'Ai di chuyển nhiều nhất?',
  'Độ rộng & chiều dài đội hình?',
  'xG của trận này là bao nhiêu?',
] as const;

function renderInlineBold(text: string) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) =>
    part.startsWith('**') && part.endsWith('**') && part.length > 4 ? (
      <strong key={idx}>{part.slice(2, -2)}</strong>
    ) : (
      <span key={idx}>{part}</span>
    ),
  );
}

function FormattedTextBlock({ text }: { text: string }) {
  const lines = text.split('\n');
  const nodes: ReactNode[] = [];
  let listItems: string[] = [];

  const flushList = (keyPrefix: string) => {
    if (listItems.length === 0) return;
    nodes.push(
      <ul key={`${keyPrefix}-ul`} style={{ margin: '6px 0 10px 18px', padding: 0 }}>
        {listItems.map((item, i) => (
          <li key={i} style={{ marginBottom: 4, lineHeight: 1.55 }}>
            {renderInlineBold(item)}
          </li>
        ))}
      </ul>,
    );
    listItems = [];
  };

  lines.forEach((rawLine, idx) => {
    const line = rawLine.trim();
    if (!line) {
      flushList(`empty-${idx}`);
      return;
    }
    if (line.startsWith('# ')) {
      flushList(`h1-${idx}`);
      nodes.push(
        <h3 key={`h1-${idx}`} style={{ margin: '8px 0 6px', fontSize: 16 }}>
          {renderInlineBold(line.slice(2))}
        </h3>,
      );
    } else if (line.startsWith('## ')) {
      flushList(`h2-${idx}`);
      nodes.push(
        <h4 key={`h2-${idx}`} style={{ margin: '12px 0 4px', fontSize: 14, color: 'var(--accent, #e5c158)' }}>
          {renderInlineBold(line.slice(3))}
        </h4>,
      );
    } else if (line.startsWith('- ')) {
      listItems.push(line.slice(2));
    } else {
      flushList(`p-${idx}`);
      nodes.push(
        <p key={`p-${idx}`} style={{ margin: '6px 0', lineHeight: 1.55 }}>
          {renderInlineBold(line)}
        </p>,
      );
    }
  });
  flushList('end');
  return <div className="formatted-report">{nodes}</div>;
}

export function AnalystPanel({ report, jobId }: { report: MatchReport; jobId: string | null }) {
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState<AnalystAnswer | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [markdown, setMarkdown] = useState('');
  const [reportOpen, setReportOpen] = useState(false);
  const [language, setLanguage] = useState<'vi' | 'en'>('vi');

  useEffect(() => {
    setQuestion('');
    setAnswer(null);
    setError('');
    setMarkdown('');
    setReportOpen(false);
    if (!jobId) return;
    let cancelled = false;
    void getJobMarkdown(jobId, language)
      .then(md => {
        if (!cancelled) {
          setMarkdown(md);
          setReportOpen(true);
        }
      })
      .catch(() => {
        // Nút tải báo cáo thủ công vẫn khả dụng nếu tự động tải thất bại.
      });
    return () => {
      cancelled = true;
    };
  }, [report, jobId, language]);

  async function submitQuestion(text: string) {
    const trimmed = text.trim();
    if (!jobId || !trimmed) return;
    setQuestion(trimmed);
    setBusy(true);
    setError('');
    try {
      setAnswer(await askJobAnalyst(jobId, trimmed, language));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function loadMarkdown() {
    if (!jobId) return;
    setBusy(true);
    setError('');
    try {
      setMarkdown(await getJobMarkdown(jobId, language));
      setReportOpen(true);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <div className="eyebrow">Trợ lý phân tích trận đấu</div>
          <h3>Hỏi đáp Trợ lý AI</h3>
        </div>
        <select
          aria-label="Ngôn ngữ trợ lý"
          disabled={busy}
          value={language}
          onChange={e => {
            setLanguage(e.target.value as 'vi' | 'en');
            setAnswer(null);
            setMarkdown('');
          }}
        >
          <option value="vi">Tiếng Việt</option>
          <option value="en">English</option>
        </select>
      </div>

      <div className="panel-body">
        {!jobId && (
          <p className="notice">
            Chế độ tệp cục bộ · Hỏi đáp Trợ lý AI và xem báo cáo tự động cần kết nối máy chủ phân tích.
          </p>
        )}

        {jobId && (
          <div className="toolbar" style={{ marginTop: 8 }} aria-label="Câu hỏi gợi ý nhanh">
            {QUICK_QUESTIONS.map(q => (
              <button
                key={q}
                type="button"
                disabled={busy}
                onClick={() => void submitQuestion(q)}
              >
                {q}
              </button>
            ))}
          </div>
        )}

        <form
          onSubmit={e => {
            e.preventDefault();
            void submitQuestion(question);
          }}
          className="ask-row"
        >
          <input
            aria-label="Câu hỏi cho trợ lý AI"
            value={question}
            onChange={e => setQuestion(e.target.value)}
            placeholder="Đội nào kiểm soát bóng tốt hơn?"
            disabled={!jobId || busy}
          />
          <button disabled={!jobId || busy || !question.trim()}>{busy ? 'Đang xử lý…' : 'Hỏi AI →'}</button>
        </form>

        <div aria-live="polite">
          {error && <p className="error">{error}</p>}
          {answer && (
            <div className="answer">
              <span className="pill">{answer.supported ? 'Đã tổng hợp từ dữ liệu trận đấu' : 'Chưa hỗ trợ / Thiếu dữ liệu'}</span>
              <div style={{ marginTop: 8 }}>
                <FormattedTextBlock text={answer.answer} />
              </div>
              <details style={{ marginTop: 8 }}>
                <summary>Xem số liệu gốc ({answer.claims.length})</summary>
                <pre>{JSON.stringify(answer.claims, null, 2)}</pre>
              </details>
            </div>
          )}
        </div>

        <div style={{ marginTop: 14 }}>
          <button type="button" disabled={!jobId || busy} onClick={() => void loadMarkdown()}>
            Tải lại báo cáo · {language === 'vi' ? 'Tiếng Việt' : 'English'}
          </button>
          <details open={reportOpen} onToggle={e => setReportOpen(e.currentTarget.open)} style={{ marginTop: 8 }}>
            <summary>Xem báo cáo tóm tắt trận đấu</summary>
            {markdown && (
              <div style={{ marginTop: 8 }}>
                <FormattedTextBlock text={markdown} />
              </div>
            )}
          </details>
        </div>

        <details open style={{ marginTop: 10 }}>
          <summary>Lưu ý phạm vi dữ liệu · {report.honesty_notes.length}</summary>
          <ul>
            {report.honesty_notes.map((note, i) => (
              <li key={i}>{note}</li>
            ))}
          </ul>
        </details>
      </div>
    </section>
  );
}

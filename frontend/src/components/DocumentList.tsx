import { useEffect, useState } from "react";
import { FileText, Trash2, Loader2, FileType } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { listDocuments, deleteDocument, type DocumentInfo } from "@/lib/api";

interface DocumentListProps {
  refreshKey: number;
  selectedDocId: string | null;
  onSelectDoc: (id: string | null) => void;
}

const STATUS_VARIANT: Record<string, "default" | "secondary" | "destructive" | "outline"> = {
  ready: "default",
  processing: "secondary",
  error: "destructive",
};

const FILE_TYPE_LABEL: Record<string, string> = {
  pdf: "PDF",
  docx: "DOCX",
  txt: "TXT",
};

export function DocumentList({ refreshKey, selectedDocId, onSelectDoc }: DocumentListProps) {
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    listDocuments()
      .then((data) => {
        if (!cancelled) setDocs(data);
      })
      .catch(() => {
        if (!cancelled) setDocs([]);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => { cancelled = true; };
  }, [refreshKey]);

  const handleDelete = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (!confirm("Delete this document and all its chunks?")) return;
    setDeletingId(id);
    try {
      await deleteDocument(id);
      setDocs((prev) => prev.filter((d) => d.id !== id));
      if (selectedDocId === id) onSelectDoc(null);
    } catch {
      // silently fail
    } finally {
      setDeletingId(null);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center py-8">
        <Loader2 className="size-4 animate-spin text-muted-foreground" />
      </div>
    );
  }

  if (docs.length === 0) {
    return (
      <div className="px-3 py-6 text-center">
        <FileText className="mx-auto mb-2 size-8 text-muted-foreground/50" />
        <p className="text-xs text-muted-foreground">No documents yet</p>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-0.5 px-2">
      <button
        onClick={() => onSelectDoc(null)}
        className={`flex min-h-[44px] items-center gap-2 rounded-md px-2 py-2 text-left text-xs transition-colors md:min-h-0 md:py-1.5 ${
          selectedDocId === null
            ? "bg-primary/10 text-primary"
            : "hover:bg-muted text-muted-foreground"
        }`}
      >
        <FileType className="size-3.5 shrink-0" />
        <span className="truncate font-medium">All documents</span>
      </button>

      {docs.map((doc) => (
        <div
          key={doc.id}
          onClick={() => onSelectDoc(doc.id)}
          className={`group flex min-h-[44px] items-center gap-2 rounded-md px-2 py-2 text-xs transition-colors cursor-pointer md:min-h-0 md:py-1.5 ${
            selectedDocId === doc.id
              ? "bg-primary/10 text-primary"
              : "hover:bg-muted"
          }`}
        >

          <FileText className="size-3.5 shrink-0 text-muted-foreground" />
          <div className="min-w-0 flex-1">
            <p className="truncate font-medium">{doc.name}</p>
            <div className="flex items-center gap-1.5 mt-0.5">
              <Badge variant={STATUS_VARIANT[doc.status] || "outline"} className="text-[10px] h-4 px-1">
                {doc.status}
              </Badge>
              <span className="text-[10px] text-muted-foreground">
                {FILE_TYPE_LABEL[doc.file_type] || doc.file_type}
              </span>
              {doc.chunk_count > 0 && (
                <span className="text-[10px] text-muted-foreground">
                  {doc.chunk_count} chunks
                </span>
              )}
            </div>
          </div>
          <Button
            variant="ghost"
            size="icon-xs"
            className="opacity-100 md:opacity-0 md:group-hover:opacity-100 shrink-0 h-8 w-8"
            onClick={(e) => handleDelete(doc.id, e)}
            disabled={deletingId === doc.id}
          >

            {deletingId === doc.id ? (
              <Loader2 className="size-3 animate-spin" />
            ) : (
              <Trash2 className="size-3" />
            )}
          </Button>
        </div>
      ))}
    </div>
  );
}

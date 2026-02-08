import { DocumentUpload } from "@/components/DocumentUpload";
import { DocumentList } from "@/components/DocumentList";
import { Separator } from "@/components/ui/separator";
import type { UploadResponse } from "@/lib/api";

interface SidebarProps {
  refreshKey: number;
  selectedDocId: string | null;
  onSelectDoc: (id: string | null) => void;
  onUploadComplete: (doc: UploadResponse) => void;
}

export function Sidebar({
  refreshKey,
  selectedDocId,
  onSelectDoc,
  onUploadComplete,
}: SidebarProps) {
  return (
    <aside className="flex h-full w-[280px] shrink-0 flex-col border-r border-border bg-sidebar">
      <div className="px-4 py-3">
        <h2 className="text-sm font-semibold text-sidebar-foreground">Documents</h2>
      </div>

      <DocumentUpload onUploadComplete={onUploadComplete} />

      <Separator />

      <div className="flex-1 overflow-y-auto py-2">
        <DocumentList
          refreshKey={refreshKey}
          selectedDocId={selectedDocId}
          onSelectDoc={onSelectDoc}
        />
      </div>
    </aside>
  );
}

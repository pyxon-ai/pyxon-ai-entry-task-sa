import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { DocumentUpload } from "@/components/DocumentUpload";
import { DocumentList } from "@/components/DocumentList";
import { Separator } from "@/components/ui/separator";
import type { UploadResponse } from "@/lib/api";

interface SidebarProps {
  isOpen?: boolean;
  onClose?: () => void;
  refreshKey: number;
  selectedDocId: string | null;
  onSelectDoc: (id: string | null) => void;
  onUploadComplete: (doc: UploadResponse) => void;
}

export function Sidebar({
  isOpen,
  onClose,
  refreshKey,
  selectedDocId,
  onSelectDoc,
  onUploadComplete,
}: SidebarProps) {
  return (
    <aside
      className={`absolute inset-y-0 left-0 z-50 flex h-full w-[280px] flex-col border-r border-border bg-sidebar transition-transform duration-300 md:static md:translate-x-0 ${
        isOpen ? "translate-x-0" : "-translate-x-full"
      }`}
    >
      <div className="flex items-center justify-between px-4 py-3">
        <h2 className="text-sm font-semibold text-sidebar-foreground">Documents</h2>
        <Button
          variant="ghost"
          size="icon"
          className="md:hidden h-11 w-11"
          onClick={onClose}
        >
          <X className="size-5" />
        </Button>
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


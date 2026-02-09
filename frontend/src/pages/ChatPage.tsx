import { useState, useCallback } from "react";
import { Sidebar } from "@/components/Sidebar";
import { ChatInterface } from "@/components/ChatInterface";


interface ChatPageProps {
  isSidebarOpen: boolean;
  setIsSidebarOpen: (open: boolean) => void;
}

export function ChatPage({ isSidebarOpen, setIsSidebarOpen }: ChatPageProps) {
  const [refreshKey, setRefreshKey] = useState(0);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);

  const handleUploadComplete = useCallback(() => {
    setRefreshKey((k) => k + 1);
  }, []);

  const handleSelectDoc = useCallback((id: string | null) => {
    setSelectedDocId(id);
    if (window.innerWidth < 768) {
      setIsSidebarOpen(false);
    }
  }, [setIsSidebarOpen]);

  return (
    <div className="relative flex h-full overflow-hidden">
      {/* Mobile Sidebar Overlay */}
      {isSidebarOpen && (
        <div
          className="fixed inset-0 z-40 bg-background/80 backdrop-blur-sm md:hidden"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      <Sidebar
        isOpen={isSidebarOpen}
        onClose={() => setIsSidebarOpen(false)}
        refreshKey={refreshKey}
        selectedDocId={selectedDocId}
        onSelectDoc={handleSelectDoc}
        onUploadComplete={handleUploadComplete}
      />
      <main className="flex-1 overflow-hidden">
        <ChatInterface selectedDocId={selectedDocId} />
      </main>
    </div>
  );
}


import { useState, useCallback } from "react";
import { Sidebar } from "@/components/Sidebar";
import { ChatInterface } from "@/components/ChatInterface";


export function ChatPage() {
  const [refreshKey, setRefreshKey] = useState(0);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);

  const handleUploadComplete = useCallback(() => {
    setRefreshKey((k) => k + 1);
  }, []);

  return (
    <div className="flex h-full">
      <Sidebar
        refreshKey={refreshKey}
        selectedDocId={selectedDocId}
        onSelectDoc={setSelectedDocId}
        onUploadComplete={handleUploadComplete}
      />
      <main className="flex-1">
        <ChatInterface selectedDocId={selectedDocId} />
      </main>
    </div>
  );
}

import { useState } from "react";
import { MessageSquare, BarChart3 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ChatPage } from "@/pages/ChatPage";
import { BenchmarkPage } from "@/pages/BenchmarkPage";

type Page = "chat" | "benchmark";

export function App() {
  const [currentPage, setCurrentPage] = useState<Page>("chat");

  return (
    <div dir="ltr" className="dark flex h-screen flex-col bg-background text-foreground">
      <header className="flex h-16 shrink-0 items-center justify-between border-b border-border px-6">
        <div className="flex items-center gap-2">
          <div className="flex h-14 w-48 items-center justify-start overflow-hidden">
            <img
              src="/pyxon-logo.png"
              alt="Pyxon AI"
              className="h-24 w-auto max-w-none -ml-4"
            />
          </div>
          <span className="text-sm text-muted-foreground font-medium whitespace-nowrap">Arabic RAG</span>
        </div>

        <nav className="flex items-center gap-1">
          <Button
            variant={currentPage === "chat" ? "secondary" : "ghost"}
            size="sm"
            onClick={() => setCurrentPage("chat")}
          >
            <MessageSquare className="size-3.5" data-icon="inline-start" />
            Chat
          </Button>
          <Button
            variant={currentPage === "benchmark" ? "secondary" : "ghost"}
            size="sm"
            onClick={() => setCurrentPage("benchmark")}
          >
            <BarChart3 className="size-3.5" data-icon="inline-start" />
            Benchmark
          </Button>
        </nav>
      </header>

      <div className="flex-1 overflow-hidden">
        {currentPage === "chat" ? <ChatPage /> : <BenchmarkPage />}
      </div>
    </div>
  );
}

export default App;
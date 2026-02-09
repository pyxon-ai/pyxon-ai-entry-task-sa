import { useState } from "react";
import { MessageSquare, BarChart3, Menu } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ChatPage } from "@/pages/ChatPage";
import { BenchmarkPage } from "@/pages/BenchmarkPage";

type Page = "chat" | "benchmark";

export function App() {
  const [currentPage, setCurrentPage] = useState<Page>("chat");
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);

  const navigateTo = (page: Page) => {
    setCurrentPage(page);
    setIsSidebarOpen(false);
  };

  return (
    <div dir="ltr" className="dark flex h-screen flex-col bg-background text-foreground">
      <header className="flex h-16 shrink-0 items-center justify-between border-b border-border px-4 md:px-6">
        <div className="flex items-center gap-2">
          {currentPage === "chat" && (
            <Button
              variant="ghost"
              size="icon"
              className="md:hidden -ml-2 h-11 w-11"
              onClick={() => setIsSidebarOpen(!isSidebarOpen)}
            >
              <Menu className="size-5" />
            </Button>
          )}
          <div className="flex h-14 w-32 md:w-48 items-center justify-start overflow-hidden">
            <img
              src="/pyxon-logo.png"
              alt="Pyxon AI"
              className="h-16 md:h-24 w-auto max-w-none -ml-2 md:-ml-4"
            />
          </div>
          <span className="hidden sm:inline text-sm text-muted-foreground font-medium whitespace-nowrap">Arabic RAG</span>
        </div>

        <nav className="flex items-center gap-1">
          <Button
            variant={currentPage === "chat" ? "secondary" : "ghost"}
            size="sm"
            onClick={() => navigateTo("chat")}
            className="h-11 px-2 md:px-3"
          >
            <MessageSquare className="size-3.5" data-icon="inline-start" />
            <span className="hidden sm:inline">Chat</span>
          </Button>
          <Button
            variant={currentPage === "benchmark" ? "secondary" : "ghost"}
            size="sm"
            onClick={() => navigateTo("benchmark")}
            className="h-11 px-2 md:px-3"
          >
            <BarChart3 className="size-3.5" data-icon="inline-start" />
            <span className="hidden sm:inline">Benchmark</span>
          </Button>
        </nav>
      </header>

      <div className="flex-1 overflow-hidden">
        {currentPage === "chat" ? (
          <ChatPage isSidebarOpen={isSidebarOpen} setIsSidebarOpen={setIsSidebarOpen} />
        ) : (
          <BenchmarkPage />
        )}
      </div>
    </div>
  );
}


export default App;
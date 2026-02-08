import { useState } from "react";
import { ChevronDown, ChevronRight, Minimize2, Maximize2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { ChunkResult } from "@/lib/api";

interface ChunkDetailsProps {
  chunks: ChunkResult[];
}

export function ChunkDetails({ chunks }: ChunkDetailsProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [expandedChunks, setExpandedChunks] = useState<Set<number>>(new Set());

  if (chunks.length === 0) return null;

  const toggleChunkExpansion = (index: number) => {
    setExpandedChunks((prev) => {
      const next = new Set(prev);
      if (next.has(index)) {
        next.delete(index);
      } else {
        next.add(index);
      }
      return next;
    });
  };

  return (
    <div className="mt-2">
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground transition-colors"
      >
        {isOpen ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
        Show retrieved chunks ({chunks.length})
      </button>

      {isOpen && (
        <div className="mt-2 space-y-2">
          {chunks.map((chunk, i) => {
            const isExpanded = expandedChunks.has(i);
            const isLongText = chunk.text.length > 500;

            return (
              <div
                key={i}
                className="rounded-md border border-border/50 bg-muted/30 p-2.5 text-xs"
              >
                <div className="mb-1.5 flex items-center justify-between gap-2 flex-wrap">
                  <div className="flex items-center gap-2 flex-wrap">
                    <Badge variant="outline" className="text-[10px] h-4 px-1">
                      {chunk.chunk_type}
                    </Badge>
                    <span className="text-muted-foreground">
                      Score: {chunk.score.toFixed(3)}
                    </span>
                    <span className="text-muted-foreground">
                      {chunk.document_name}
                    </span>
                    <span className="text-muted-foreground">
                      #{chunk.chunk_index}
                    </span>
                  </div>
                  {isLongText && (
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-5 w-5"
                      onClick={() => toggleChunkExpansion(i)}
                      title={isExpanded ? "Collapse" : "Expand"}
                    >
                      {isExpanded ? (
                        <Minimize2 className="size-3" />
                      ) : (
                        <Maximize2 className="size-3" />
                      )}
                    </Button>
                  )}
                </div>
                <p dir="auto" className="text-foreground/80 leading-relaxed whitespace-pre-wrap">
                  {!isExpanded && isLongText
                    ? chunk.text.slice(0, 500) + "..."
                    : chunk.text}
                </p>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

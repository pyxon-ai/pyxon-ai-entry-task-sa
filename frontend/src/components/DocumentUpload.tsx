import { useCallback, useState } from "react";
import { Upload, Loader2 } from "lucide-react";
import { uploadDocument, type UploadResponse } from "@/lib/api";

interface DocumentUploadProps {
  onUploadComplete: (doc: UploadResponse) => void;
}

export function DocumentUpload({ onUploadComplete }: DocumentUploadProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<string | null>(null);

  const ACCEPTED_TYPES = [
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
  ];
  const ACCEPTED_EXTENSIONS = [".pdf", ".docx", ".txt"];

  const isValidFile = (file: File) => {
    const ext = file.name.split(".").pop()?.toLowerCase();
    return (
      ACCEPTED_TYPES.includes(file.type) ||
      ACCEPTED_EXTENSIONS.includes(`.${ext}`)
    );
  };

  const handleUpload = useCallback(
    async (file: File) => {
      if (!isValidFile(file)) {
        setError("Unsupported file type. Use PDF, DOCX, or TXT.");
        return;
      }

      setIsUploading(true);
      setError(null);
      setProgress("Uploading and processing...");

      try {
        const result = await uploadDocument(file);
        setProgress(null);
        onUploadComplete(result);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Upload failed");
        setProgress(null);
      } finally {
        setIsUploading(false);
      }
    },
    [onUploadComplete]
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      const file = e.dataTransfer.files[0];
      if (file) handleUpload(file);
    },
    [handleUpload]
  );

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleUpload(file);
    e.target.value = "";
  };

  return (
    <div className="px-3 pb-3">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`relative rounded-lg border-2 border-dashed p-4 text-center transition-colors ${
          isDragging
            ? "border-primary bg-primary/5"
            : "border-border hover:border-primary/50"
        } ${isUploading ? "pointer-events-none opacity-60" : ""}`}
      >
        {isUploading ? (
          <div className="flex flex-col items-center gap-2 py-2">
            <Loader2 className="size-6 animate-spin text-primary" />
            <p className="text-xs text-muted-foreground">{progress}</p>
          </div>
        ) : (
          <label className="flex cursor-pointer flex-col items-center gap-2 py-2">
            <Upload className="size-5 text-muted-foreground" />
            <div>
              <p className="text-xs font-medium">Drop file or click to upload</p>
              <p className="text-xs text-muted-foreground">PDF, DOCX, TXT</p>
            </div>
            <input
              type="file"
              className="hidden"
              accept=".pdf,.docx,.txt"
              onChange={handleFileInput}
            />
          </label>
        )}
      </div>

      {error && (
        <p className="mt-2 text-xs text-destructive">{error}</p>
      )}
    </div>
  );
}

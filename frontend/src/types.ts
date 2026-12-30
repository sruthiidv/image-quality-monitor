export type QualityLabel = 'ACCEPTABLE' | 'DEGRADED' | 'POTENTIALLY_DEFECTIVE';
export type DefectStatus = 'detected' | 'not_detected';

export interface Issue {
  type: 'blur' | 'noise' | 'underexposure' | 'overexposure' | 'severe_degradation';
  severity: 'low' | 'medium' | 'high';
  confidence: number;
}

export interface Analysis {
  id: string;
  created_at: string;
  original_filename: string;
  quality_score: number;
  quality_label: QualityLabel;
  issues: Issue[];
  image_stats: Record<string, number>;
  defect: { status: DefectStatus; type: string | null; confidence: number; heatmap: string };
  model_version: string;
  defect_model_version: string;
}

export interface HistoryPage {
  items: Array<Pick<Analysis, 'id' | 'created_at' | 'original_filename' | 'quality_score' | 'quality_label'>>;
  limit: number;
  offset: number;
  total: number;
}

import { HeroSection } from './landing/HeroSection';
import { HowItWorksSection } from './landing/HowItWorksSection';
import { LandingNav } from './landing/LandingNav';
import { ScrollStorySection } from './landing/ScrollStorySection';
import { StudioPreviewSection } from './landing/StudioPreviewSection';
import { TacticalTabsSection } from './landing/TacticalTabsSection';
import { TechnologySection } from './landing/TechnologySection';

export type WorkspaceView =
  | 'overview'
  | 'library'
  | 'studio'
  | 'tactical'
  | 'players'
  | 'reports'
  | 'diagnostics';

export function LandingPage({
  onEnterWorkspace,
  apiOnline,
  jobCount,
}: {
  onEnterWorkspace: (view: WorkspaceView) => void;
  apiOnline: boolean;
  jobCount: number;
}) {
  return (
    <div id="landing" className="lp-root">
      <LandingNav onEnterWorkspace={onEnterWorkspace} />
      <main>
        <HeroSection
          onEnterWorkspace={onEnterWorkspace}
          apiOnline={apiOnline}
          jobCount={jobCount}
        />
        <ScrollStorySection />
        <TechnologySection />
        <StudioPreviewSection onEnterWorkspace={onEnterWorkspace} />
        <TacticalTabsSection />
        <HowItWorksSection onEnterWorkspace={onEnterWorkspace} />
      </main>
    </div>
  );
}

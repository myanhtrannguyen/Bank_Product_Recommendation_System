import { Link, useRouterState } from "@tanstack/react-router";
import { BarChart3, CircleHelp, Layers3, UsersRound } from "lucide-react";
import type { ReactNode } from "react";

const navigation = [
  { label: "Customer list", to: "/", icon: UsersRound },
  { label: "Segments", to: "/segments", icon: Layers3 },
  { label: "Model results", to: "/models", icon: BarChart3 },
] as const;

function CoinMark() {
  return (
    <svg aria-hidden="true" viewBox="0 0 48 48" className="size-11 shrink-0 text-brand-gold">
      <circle cx="19" cy="21" r="14" fill="currentColor" />
      <circle cx="30" cy="27" r="14" fill="currentColor" fillOpacity=".78" />
      <circle cx="19" cy="21" r="9.5" fill="none" stroke="var(--brand-navy)" strokeWidth="1.7" />
      <circle cx="30" cy="27" r="9.5" fill="none" stroke="var(--brand-navy)" strokeWidth="1.7" />
      <path d="M16 21h6m-3-3v6m8 3h6m-3-3v6" stroke="var(--brand-navy)" strokeWidth="1.7" strokeLinecap="round" />
    </svg>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = useRouterState({ select: (router) => router.location.pathname });

  return (
    <div className="flex min-h-screen bg-background">
      <aside className="sticky top-0 flex h-screen w-[76px] shrink-0 flex-col bg-brand-navy text-brand-navy-foreground md:w-64">
        <div className="flex min-h-24 items-center justify-center gap-3 border-b border-sidebar-border px-3 md:justify-start md:px-5">
          <CoinMark />
          <div className="hidden min-w-0 md:block">
            <p className="text-[13px] font-bold leading-[1.25] tracking-[-0.02em]">Are You Still<br />Banking With Us?</p>
            <p className="mt-1 text-[10px] font-medium uppercase tracking-[0.17em] text-sidebar-foreground/60">Customer intelligence</p>
          </div>
        </div>

        <div className="px-2 pt-8 md:px-4">
          <p className="mb-3 hidden px-3 text-[10px] font-semibold uppercase tracking-[0.18em] text-sidebar-foreground/50 md:block">Workspace</p>
          <nav aria-label="Main navigation" className="space-y-1.5">
            {navigation.map(({ label, to, icon: Icon }) => {
              const active = to === "/" ? pathname === "/" : pathname.startsWith(to);
              return (
                <Link
                  key={to}
                  to={to}
                  aria-current={active ? "page" : undefined}
                  title={label}
                  className={`group flex min-h-11 items-center justify-center gap-3 rounded-xl px-2.5 text-sm font-medium transition-colors duration-200 md:justify-start md:px-3 ${active ? "bg-sidebar-accent text-sidebar-accent-foreground shadow-sm" : "text-sidebar-foreground/75 hover:bg-sidebar-accent/70 hover:text-sidebar-foreground"}`}
                >
                  <Icon aria-hidden="true" className={`size-[18px] shrink-0 ${active ? "text-brand-gold" : ""}`} />
                  <span className="sr-only md:not-sr-only">{label}</span>
                  {active && <span className="ml-auto hidden size-1.5 rounded-full bg-brand-gold md:block" />}
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="mt-auto p-2 md:p-4">
          <div className="rounded-2xl border border-sidebar-border bg-sidebar-accent/55 p-3 text-center md:p-4 md:text-left">
            <div className="mx-auto flex size-8 items-center justify-center rounded-full bg-brand-gold/15 text-brand-gold md:mx-0">
              <CircleHelp aria-hidden="true" className="size-4" />
            </div>
            <p className="mt-3 hidden text-xs font-semibold md:block">A demo workspace</p>
            <p className="mt-1 hidden text-[11px] leading-relaxed text-sidebar-foreground/65 md:block">Historical Santander snapshot for a guided product walkthrough.</p>
            <span className="sr-only md:hidden">Demo workspace</span>
          </div>
          <div className="mt-4 hidden items-center gap-3 px-2 pb-1 md:flex">
            <div className="flex size-8 items-center justify-center rounded-full border border-sidebar-border bg-sidebar-accent text-[11px] font-semibold text-sidebar-foreground">AY</div>
            <div className="min-w-0">
              <p className="truncate text-xs font-medium">Banking team</p>
              <p className="text-[10px] text-sidebar-foreground/55">Demo access</p>
            </div>
          </div>
        </div>
      </aside>

      <div className="min-w-0 flex-1">
        <header className="sticky top-0 z-30 flex h-[68px] items-center justify-between border-b border-border/80 bg-card/90 px-4 backdrop-blur-md sm:px-7 lg:px-9">
          <div className="flex items-center gap-3">
            <span className="hidden size-2 rounded-full bg-brand-gold sm:block" />
            <span className="text-xs font-semibold uppercase tracking-[0.12em] text-muted-foreground">Snapshot</span>
            <span className="rounded-lg bg-brand-blue-soft px-2.5 py-1.5 text-xs font-bold tracking-wide text-brand-blue">FEB 2016</span>
          </div>
          <div className="flex items-center gap-2.5">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-border bg-background px-2.5 py-1.5 text-[11px] font-medium text-muted-foreground sm:px-3 sm:text-xs">
              <span className="size-1.5 rounded-full bg-emerald-500" />
              Demo data
            </span>
            <div className="flex size-8 items-center justify-center rounded-full bg-brand-navy text-[11px] font-bold text-brand-navy-foreground md:hidden">AY</div>
            <div className="hidden items-center gap-2 border-l border-border pl-3 sm:flex">
              <div className="flex size-8 items-center justify-center rounded-full bg-brand-blue-soft text-[11px] font-bold text-brand-blue">AY</div>
              <span className="text-xs font-semibold text-foreground">Analyst view</span>
            </div>
          </div>
        </header>
        <main className="mx-auto w-full max-w-[1480px] px-4 pb-14 pt-7 sm:px-7 sm:pt-9 lg:px-10">
          {children}
        </main>
      </div>
    </div>
  );
}

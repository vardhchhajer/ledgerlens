import type { Metadata, Viewport } from 'next'
import './globals.css'
import './landing.css'

export const metadata: Metadata = {
  title: 'LedgerLens — AI-Assisted Audit Analytics',
  description: 'Analyze financial data, prioritize unusual transactions, and review explainable audit signals.',
}

export const viewport: Viewport = {
  colorScheme: 'light',
  themeColor: '#132d40',
  userScalable: true,
}

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="bg-background">
      <body className="antialiased" suppressHydrationWarning>
        {children}
      </body>
    </html>
  )
}

'use client'

import Link from 'next/link'
import { LogIn, LogOut } from 'lucide-react'
import { useEffect, useState } from 'react'

type AuthUser = { name: string; email: string }

export function SiteAuth() {
  const [user, setUser] = useState<AuthUser | null | undefined>(undefined)

  useEffect(() => {
    fetch('/api/auth/session', { credentials: 'include' })
      .then((response) => response.ok ? response.json() : { user: null })
      .then((payload) => setUser(payload.user || null))
      .catch(() => setUser(null))
  }, [])

  const logout = async () => {
    await fetch('/api/auth/logout', { method: 'POST', credentials: 'include' })
    setUser(null)
  }

  if (user === undefined) return <span className="site-auth-loading" aria-label="Checking sign-in status" />

  if (user) {
    return (
      <span className="site-auth-user">
        <span className="site-auth-name">{user.name}</span>
        <button className="ll-text-link site-auth-button" onClick={logout} type="button">
          <LogOut size={15} /> Log out
        </button>
      </span>
    )
  }

  return (
    <Link className="ll-text-link site-auth-login" href="/workspace">
      <LogIn size={15} /> Log in
    </Link>
  )
}

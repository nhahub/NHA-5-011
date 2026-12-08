import React, { useMemo, useRef, useState, useEffect } from "react";
import {
  Bell,
  ChevronDown,
  Menu,
  Search,
  User,
  ArrowRight,
  Check,
} from "lucide-react";
import { useCirp } from "../../context/CirpContext";
import { RiskBadge } from "../ui/RiskBadge";
import { formatPercent } from "../../utils/analytics";

interface TopBarProps {
  onOpenMobileMenu: () => void;
}

const AVATAR_URL = new URL("../../assets/images/avatar_male_sergio_chambers.jpg", import.meta.url).href;
const ACCOUNT_NAME = "Sergio Chambers";

export const TopBar: React.FC<TopBarProps> = ({ onOpenMobileMenu }) => {
  const {
    scoredCustomers,
    openCustomerDetails,
    setActivePage,
    datasetMeta,
    notifications,
    markAllNotificationsRead,
  } = useCirp();

  const [searchTerm, setSearchTerm] = useState("");
  const [searchFocused, setSearchFocused] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [avatarFailed, setAvatarFailed] = useState(false);

  const searchRef = useRef<HTMLDivElement>(null);
  const notifRef = useRef<HTMLDivElement>(null);
  const profileRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (searchRef.current && !searchRef.current.contains(e.target as Node)) {
        setSearchFocused(false);
      }
      if (notifRef.current && !notifRef.current.contains(e.target as Node)) {
        setNotifOpen(false);
      }
      if (profileRef.current && !profileRef.current.contains(e.target as Node)) {
        setProfileOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const searchMatches = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    if (!q) return [];
    return scoredCustomers
      .filter(
        (c) =>
          c.customerId.toLowerCase().includes(q) ||
          (c.name ?? "").toLowerCase().includes(q) ||
          c.segment.toLowerCase().includes(q) ||
          (c.preferredCategory ?? "").toLowerCase().includes(q)
      )
      .slice(0, 6);
  }, [searchTerm, scoredCustomers]);

  const unreadCount = notifications.filter((n) => !n.read).length;

  return (
    <header className="sticky top-0 z-30 h-16 bg-white border-b border-slate-200 px-4 sm:px-6 flex items-center justify-between gap-4">
      {/* Left: Mobile Menu Trigger + Compact Brand Context */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="lg:hidden p-2 rounded-lg text-slate-600 hover:bg-slate-100 hover:text-[#101828]"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div className="hidden sm:flex items-center gap-2 text-xs text-slate-500 min-w-0">
          <span className="font-semibold text-[#101828] whitespace-nowrap">
            CIRP Analytics
          </span>
          <span aria-hidden="true">/</span>
          <span
            className={`truncate font-medium ${
              datasetMeta.sourceType === "empty" ? "text-slate-600" : "text-[#2563EB]"
            }`}
          >
            {datasetMeta.sourceType === "empty"
              ? "No invoice analysis loaded"
              : `Actual Upload: ${datasetMeta.name}`}
          </span>
        </div>
      </div>

      {/* Center: Working Global Customer Search */}
      <div ref={searchRef} className="relative flex-1 max-w-md">
        <div className="relative">
          <Search
            className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
            aria-hidden="true"
          />
          <input
            type="search"
            value={searchTerm}
            onFocus={() => setSearchFocused(true)}
            onChange={(e) => {
              setSearchTerm(e.target.value);
              setSearchFocused(true);
            }}
            placeholder="Search customer ID, name, or segment..."
            aria-label="Global customer search"
            className="w-full h-9 pl-9 pr-3 text-sm bg-[#F8FAFC] border border-slate-200 rounded-lg text-[#101828] placeholder:text-slate-400 focus:outline-none focus:bg-white focus:border-[#2563EB] focus:ring-2 focus:ring-[#2563EB]/15"
          />
        </div>

        {searchFocused && searchTerm.trim().length > 0 && (
          <div className="absolute left-0 right-0 mt-1.5 bg-white border border-slate-200 rounded-xl shadow-lg overflow-hidden z-40">
            {searchMatches.length === 0 ? (
              <div className="px-4 py-3 text-xs text-slate-500">
                No customers matched "{searchTerm}".
              </div>
            ) : (
              <div className="divide-y divide-slate-100">
                {searchMatches.map((c) => (
                  <button
                    key={c.customerId}
                    type="button"
                    onClick={() => {
                      openCustomerDetails(c.customerId);
                      setSearchTerm("");
                      setSearchFocused(false);
                    }}
                    className="w-full px-3.5 py-2.5 text-left hover:bg-slate-50 flex items-center justify-between gap-3"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 text-xs">
                        <span className="font-mono-tabular font-semibold text-[#101828]">
                          {c.customerId}
                        </span>
                        <span className="text-slate-600 truncate">{c.name}</span>
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5 truncate">
                        {c.segment} · {formatPercent(c.churnProbability)} churn prob.
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <RiskBadge level={c.riskLevel} compact />
                      <ArrowRight className="w-3.5 h-3.5 text-slate-400" />
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right: Notifications & User Profile */}
      <div className="flex items-center gap-2 sm:gap-3 shrink-0">
        {/* Notifications Popover */}
        <div ref={notifRef} className="relative">
          <button
            type="button"
            onClick={() => {
              setNotifOpen((prev) => !prev);
              setProfileOpen(false);
            }}
            aria-label={`Notifications (${unreadCount} unread)`}
            className="relative p-2 rounded-lg text-slate-600 hover:bg-slate-100 hover:text-[#101828] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2563EB]"
          >
            <Bell className="w-4 h-4" />
            {unreadCount > 0 && (
              <span className="absolute -top-0.5 -right-0.5 min-w-[16px] h-4 px-1 rounded-full bg-[#2563EB] text-white text-[10px] font-semibold flex items-center justify-center font-mono-tabular">
                {unreadCount}
              </span>
            )}
          </button>

          {notifOpen && (
            <div className="absolute right-0 mt-2 w-80 bg-white border border-slate-200 rounded-xl shadow-lg z-40 overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-100 flex items-center justify-between">
                <span className="text-xs font-semibold text-[#101828]">Intelligence Alerts</span>
                {unreadCount > 0 && (
                  <button
                    type="button"
                    onClick={markAllNotificationsRead}
                    className="text-[11px] font-medium text-[#2563EB] hover:underline flex items-center gap-1"
                  >
                    <Check className="w-3 h-3" />
                    Mark all read
                  </button>
                )}
              </div>
              <div className="max-h-80 overflow-y-auto divide-y divide-slate-100">
                {notifications.map((n) => (
                  <button
                    key={n.id}
                    type="button"
                    onClick={() => {
                      if (n.targetPage) setActivePage(n.targetPage);
                      setNotifOpen(false);
                    }}
                    className={`w-full text-left px-4 py-3 hover:bg-slate-50 transition-colors ${
                      n.read ? "bg-white" : "bg-blue-50/35"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-[#101828]">{n.title}</span>
                      <span className="text-[11px] text-slate-400 shrink-0">{n.timestamp}</span>
                    </div>
                    <p className="mt-1 text-xs text-slate-600 leading-relaxed">{n.detail}</p>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* User Profile Popover */}
        <div ref={profileRef} className="relative">
          <button
            type="button"
            onClick={() => {
              setProfileOpen((prev) => !prev);
              setNotifOpen(false);
            }}
            className="flex items-center gap-2.5 pl-1.5 pr-2 py-1 rounded-lg hover:bg-slate-100 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2563EB]"
          >
            {!avatarFailed ? (
              <img
                src={AVATAR_URL}
                alt={`${ACCOUNT_NAME}, Retention Director`}
                referrerPolicy="no-referrer"
                onError={() => setAvatarFailed(true)}
                className="w-8 h-8 rounded-full object-cover border border-slate-200 shrink-0"
              />
            ) : (
              <div className="w-8 h-8 rounded-full bg-[#101828] text-white flex items-center justify-center shrink-0">
                <User className="w-4 h-4" />
              </div>
            )}
            <div className="hidden md:block text-left leading-tight">
              <div className="text-xs font-semibold text-[#101828] whitespace-nowrap">
                {ACCOUNT_NAME}
              </div>
              <div className="text-[11px] text-slate-500 whitespace-nowrap">
                Retention Lead
              </div>
            </div>
            <ChevronDown className="w-3.5 h-3.5 text-slate-400 hidden md:block" />
          </button>

          {profileOpen && (
            <div className="absolute right-0 mt-2 w-60 bg-white border border-slate-200 rounded-xl shadow-lg z-40 py-2">
              <div className="px-4 py-2.5 border-b border-slate-100">
                <div className="text-xs font-semibold text-[#101828]">{ACCOUNT_NAME}</div>
                <div className="text-[11px] text-slate-500">Director of Customer Retention</div>
              </div>
              <button
                type="button"
                onClick={() => {
                  setActivePage("data-management");
                  setProfileOpen(false);
                }}
                className="w-full px-4 py-2 text-left text-xs text-slate-700 hover:bg-slate-50"
              >
                Manage Customer Datasets
              </button>
              <button
                type="button"
                onClick={() => {
                  setActivePage("settings");
                  setProfileOpen(false);
                }}
                className="w-full px-4 py-2 text-left text-xs text-slate-700 hover:bg-slate-50"
              >
                Switch Active ML Model & Thresholds
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
